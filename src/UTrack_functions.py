"""UTrack: Lagrangian Atmospheric Moisture Tracking Model (v2.1.0)

Core numerical routines and data management classes for global forward and backward
atmospheric moisture tracking.

Copyright (C) 2026 Vittorio Giordano and contributors.
Based on the original UTrack model by Obbe A. Tuinenburg and Arie Staal (2020, HESS).
Licensed under the GNU General Public License v3.0 (see LICENSE for details).
"""

import os
import time
from datetime import datetime, timedelta

import numpy as np
import xarray as xr
from numba import get_num_threads, njit, prange


# CORE PHYSICS, POOL & UTILITY ROUTINES
# -----------------------------------------

# Canonical ERA5 pressure-level sets [hPa], ordered surface-to-top (descending)
ERA5_PRESSURE_LEVELS_13 = [
    1000,
    925,
    850,
    700,
    600,
    500,
    400,
    300,
    250,
    200,
    150,
    100,
    50,
]

ERA5_PRESSURE_LEVELS_25 = [
    1000,
    975,
    950,
    925,
    900,
    875,
    850,
    825,
    800,
    775,
    750,
    700,
    650,
    600,
    550,
    500,
    450,
    400,
    350,
    300,
    250,
    200,
    150,
    100,
    50,
]

ERA5_PRESSURE_LEVELS_37 = [
    1000,
    975,
    950,
    925,
    900,
    875,
    850,
    825,
    800,
    775,
    750,
    700,
    650,
    600,
    550,
    500,
    450,
    400,
    350,
    300,
    250,
    225,
    200,
    175,
    150,
    125,
    100,
    70,
    50,
    30,
    20,
    10,
    7,
    5,
    3,
    2,
    1,
]


def resolve_vertical_levels(vertical_levels=25):
    """Resolve YAML ``physics.vertical_levels`` into a descending hPa level list.

    Accepts integer presets ``13`` (WeatherBench 2 / ARCO-ERA5 13 levels),
    ``25`` (standard UTrack, 1000..50 hPa), ``37`` (full ERA5, 1000..1 hPa),
    string aliases (``"13"``, ``"25"``, ``"37"``), or an explicit sequence of
    positive pressure levels in hPa (sorted descending).
    """
    if isinstance(vertical_levels, (int, np.integer)) and not isinstance(
        vertical_levels, bool
    ):
        n = int(vertical_levels)
        if n == 13:
            return list(ERA5_PRESSURE_LEVELS_13)
        if n == 25:
            return list(ERA5_PRESSURE_LEVELS_25)
        if n == 37:
            return list(ERA5_PRESSURE_LEVELS_37)
        raise ValueError(
            f"Unsupported integer physics.vertical_levels={n}. "
            "Use 13, 25, 37, or an explicit list of ERA5 pressure levels [hPa]."
        )
    if isinstance(vertical_levels, str):
        s = vertical_levels.strip()
        if s == "13":
            return list(ERA5_PRESSURE_LEVELS_13)
        if s == "25":
            return list(ERA5_PRESSURE_LEVELS_25)
        if s == "37":
            return list(ERA5_PRESSURE_LEVELS_37)
        raise ValueError(
            f"Unsupported string physics.vertical_levels='{vertical_levels}'. "
            "Use 13, 25, 37, or an explicit list of ERA5 pressure levels [hPa]."
        )
    if isinstance(vertical_levels, (list, tuple, np.ndarray)):
        levs = sorted({int(x) for x in vertical_levels}, reverse=True)
        if len(levs) < 2 or any(x <= 0 for x in levs):
            raise ValueError(
                f"Explicit physics.vertical_levels must contain at least 2 positive hPa levels; got {vertical_levels}."
            )
        return levs
    raise ValueError(
        f"Invalid physics.vertical_levels={vertical_levels!r}. "
        "Use 25, 37, or an explicit list of ERA5 pressure levels [hPa]."
    )

def _resolve_dask_num_workers():
    """Return a bounded local Dask worker count for Zarr buffer loads.

    Uses DASK_NUM_WORKERS > SLURM_CPUS_PER_TASK > numba.get_num_threads(),
    capped to [1, 32] so many-core nodes do not spawn hundreds of contending
    I/O threads during batched Zarr reads. Applied locally via
    `.compute(num_workers=...)` with zero effect on Numba or OpenMP threads.
    """
    for env_var in ("DASK_NUM_WORKERS", "SLURM_CPUS_PER_TASK"):
        val = os.environ.get(env_var)
        if val:
            try:
                return max(1, min(int(val), 32))
            except ValueError:
                pass
    return max(1, min(int(get_num_threads()), 32))


def resolve_start_from_surface(raw_value, forward_tracking):
    """Resolve `physics.start_from_surface` from YAML config based on tracking direction.

    Supported values:
      - `"auto"` or `None` (recommended): automatically `True` for forward tracking
        (surface evaporation release) and `False` for backward tracking (vertical
        column moisture-weighted precipitation release).
      - Explicit boolean (`True` / `False`, or string `"true"` / `"false"`):
        * Forward + explicit `False`: allowed (vertically distributed forward release),
          logged as an explicit override.
        * Backward + explicit `True`: backward precipitation release is physically
          vertical (`q * dp`), so forced to `False` with a warning to keep NetCDF
          metadata accurate.

    Returns
    -------
    start_from_surface : bool
        Resolved boolean flag.
    mode_desc : str
        Human-readable description for startup logging.
    """
    fwd = bool(forward_tracking)
    if raw_value is None or (
        isinstance(raw_value, str) and raw_value.strip().lower() in ("auto", "")
    ):
        return fwd, f"auto ({'forward -> surface' if fwd else 'backward -> vertical q*dp'})"

    if isinstance(raw_value, bool):
        explicit = raw_value
    elif isinstance(raw_value, str) and raw_value.strip().lower() in ("true", "false"):
        explicit = raw_value.strip().lower() == "true"
    else:
        raise ValueError(
            f"Invalid physics.start_from_surface={raw_value!r}. "
            "Expected 'auto', true, or false."
        )

    if not fwd and explicit:
        print(
            "WARNING: physics.start_from_surface=true is ignored in backward tracking "
            "(precipitation is released vertically via q*dp); setting start_from_surface=False."
        )
        return False, "forced False (backward mode always samples vertically)"

    if fwd and not explicit:
        print(
            "NOTE: Explicit override: physics.start_from_surface=false in forward tracking "
            "(parcels will be released vertically via q*dp instead of at the surface)."
        )
        return False, "explicit override (forward -> vertical q*dp)"

    return explicit, "explicit"


def _wrap_release_coords(start_lats, start_lons):
    """Reflect polar release jitter across ±90° and wrap longitudes into [-180°, 180°).

    Ensures parcels jittered around polar grid centers (±90°) stay uniformly inside
    the half-width polar cap (e.g., [89.875°, 90.0°]) with physically valid latitudes.
    """
    over_north = start_lats > 90.0
    if np.any(over_north):
        start_lats[over_north] = 180.0 - start_lats[over_north]
        start_lons[over_north] = start_lons[over_north] + 180.0

    over_south = start_lats < -90.0
    if np.any(over_south):
        start_lats[over_south] = -180.0 - start_lats[over_south]
        start_lons[over_south] = start_lons[over_south] + 180.0

    start_lons = ((start_lons + 180.0) % 360.0) - 180.0
    return start_lats, start_lons


@njit
def get_nearest_level_index(target_lev, levels):
    """Find the index of the nearest vertical pressure level."""
    return np.abs(levels - target_lev).argmin()


@njit
def compute_specific_humidity_surface(dewpoint, pressure_pa):
    """Compute surface specific humidity from 2-meter dew point temperature.

    Incorporates mixed-phase saturation vapor pressure following the ECMWF
    Integrated Forecasting System (IFS) formulation.

    Parameters
    ----------
    dewpoint : float
        2-meter dew point temperature [Kelvin].
    pressure_pa : float
        Surface atmospheric pressure [Pascals].

    Returns
    -------
    float
        Specific humidity [kg/kg].
    """
    Rd = 287.0597
    Rv = 461.5250
    t0 = 273.16
    t_i = 250.16

    # Liquid phase saturation vapor pressure
    e_water = 611.21 * np.exp(17.502 * (dewpoint - t0) / (dewpoint - 32.19))
    # Ice phase saturation vapor pressure
    e_ice = 611.21 * np.exp(22.587 * (dewpoint - t0) / (dewpoint - (-0.7)))

    alpha = (dewpoint - t_i) / (t0 - t_i)
    alpha = np.minimum(np.maximum(alpha, 0.0), 1.0)
    alpha = alpha**2

    e_actual = alpha * e_water + (1.0 - alpha) * e_ice
    q = (Rd / Rv) * e_actual / (pressure_pa - ((1.0 - (Rd / Rv)) * e_actual))
    return q


@njit
def get_starting_level_numba(
    q_profile, levels, dp, sp_val, q2_val, current_level=-999.0
):
    """Select a vertical level sampled probabilistically from the moisture profile.

    Probability density is proportional to layer water vapor mass (q * dp).
    Levels intersecting or below the surface pressure are discarded, and the
    near-surface gap between the lowest atmospheric pressure level and `sp_val`
    is represented using `q2_val`.

    Parameters
    ----------
    q_profile : np.ndarray
        1D array of specific humidity profile [kg/kg] sorted from surface to top.
    levels : np.ndarray
        1D array of pressure levels [hPa].
    dp : np.ndarray
        1D array of vertical layer thicknesses [hPa].
    sp_val : float
        Local surface pressure [hPa].
    q2_val : float
        2-meter surface specific humidity [kg/kg].
    current_level : float, optional
        Current parcel pressure level [hPa]. If -999.0, represents parcel birth
        or dry column fallback.

    Returns
    -------
    float
        Selected pressure level [hPa].
    """
    nlev = len(q_profile)
    lowest_valid_idx = -1
    q_sum = 0.0

    # Pass 1: accumulate total above-ground column moisture mass (zero heap allocation)
    for k in range(nlev):
        qk = q_profile[k]
        if not np.isnan(qk) and qk > 0.0 and levels[k] <= sp_val:
            if lowest_valid_idx == -1:
                lowest_valid_idx = k

            half_dp = dp[k] * 0.5
            P_top = levels[k] - half_dp
            P_bot = levels[k] + half_dp
            actual_P_bot = sp_val if sp_val < P_bot else P_bot

            if actual_P_bot > P_top:
                q_sum += qk * (actual_P_bot - P_top)

    surface_mass = 0.0
    if lowest_valid_idx != -1:
        P_bot_lowest = levels[lowest_valid_idx] + (dp[lowest_valid_idx] * 0.5)
        if sp_val > P_bot_lowest:
            surface_mass = q2_val * (sp_val - P_bot_lowest)
    else:
        # Fallback for completely dry column
        surface_mass = q2_val * 10.0

    if not np.isnan(surface_mass) and surface_mass > 0.0:
        q_sum += surface_mass
    else:
        surface_mass = 0.0

    # Fallback if total moisture is zero
    if q_sum <= 0.0:
        if current_level != -999.0:
            return current_level
        return (
            float(levels[lowest_valid_idx])
            if lowest_valid_idx != -1
            else float(levels[0])
        )

    r = np.random.random() * q_sum
    cumsum = 0.0

    # Surface gap level
    if surface_mass > 0.0:
        cumsum += surface_mass
        if cumsum >= r:
            return float(sp_val)

    # Pass 2: sample ERA5 pressure level from identical moisture-mass CDF
    for k in range(nlev):
        qk = q_profile[k]
        if not np.isnan(qk) and qk > 0.0 and levels[k] <= sp_val:
            half_dp = dp[k] * 0.5
            P_top = levels[k] - half_dp
            P_bot = levels[k] + half_dp
            actual_P_bot = sp_val if sp_val < P_bot else P_bot

            if actual_P_bot > P_top:
                cumsum += qk * (actual_P_bot - P_top)
                if cumsum >= r:
                    return float(levels[k])

    # Fallback
    if current_level != -999.0:
        return current_level
    return (
        float(levels[lowest_valid_idx]) if lowest_valid_idx != -1 else float(levels[0])
    )


@njit
def insert_new_parcels_in_place(parcels, new_p):
    """Insert newly emitted parcels into preallocated static memory array.

    Overwrites rows where parcel status equals 0.0 (inactive slots).
    """
    num_new = new_p.shape[0]
    max_p = parcels.shape[0]
    n_inserted = 0

    if num_new == 0:
        return True

    for i in range(max_p):
        if parcels[i, 11] == 0.0:
            for col in range(parcels.shape[1]):
                parcels[i, col] = new_p[n_inserted, col]
            n_inserted += 1
            if n_inserted == num_new:
                return True

    return False


@njit(parallel=True)
def run_global_cleanup_step(parcels, tracking_duration_days):
    """Inactivate parcels that exceed maximum age or are depleted of moisture.

    Operates in-place with zero memory allocation and returns the exact count
    of surviving active parcels via a parallel reduction.

    Parameters
    ----------
    parcels : np.ndarray
        Global 2D parcel state array of shape (N, 14).
    tracking_duration_days : float
        Maximum allowed tracking duration in days.

    Returns
    -------
    int
        Number of active parcels remaining after cleanup.
    """
    n = parcels.shape[0]
    MST, ORIG_MST, TIME, START_TIME, STATUS = 3, 4, 5, 6, 11
    max_age_sec = tracking_duration_days * 86400.0
    active_count = 0

    for i in prange(n):
        if parcels[i, STATUS] == 0.0:
            continue

        age = np.abs(parcels[i, TIME] - parcels[i, START_TIME])
        orig_mst = parcels[i, ORIG_MST]

        # Inactivate if remaining moisture is less than 1% of initial moisture
        if orig_mst > 0.0:
            dry = (parcels[i, MST] / orig_mst) < 0.01
        else:
            dry = True

        if age > max_age_sec or dry:
            parcels[i, STATUS] = 0.0
        else:
            active_count += 1

    return active_count


# UTILITY AND INTERPOLATION ROUTINES
# -----------------------------------------


@njit
def get_grid_indices_regular(lat, lon, lat0, dlat, lon0, dlon, nlat, nlon):
    """Compute grid indices for a regular latitude/longitude grid.

    Parameters
    ----------
    lat : float
        latitude in degrees.
    lon : float
        longitude in degrees (-180 to 180 or 0 to 360).
    lat0 : float
        Origin latitude (first grid point) in degrees.
    dlat : float
        Grid latitude resolution in degrees (can be negative).
    lon0 : float
        Origin longitude (first grid point) in degrees.
    dlon : float
        Grid longitude resolution in degrees.
    nlat : int
        Total number of latitude grid points.
    nlon : int
        Total number of longitude grid points.

    Returns
    -------
    lat_idx : int
        Clamped latitude grid index.
    lon_idx : int
        Wrapped longitude grid index.
    """
    # Latitude
    r_lat = (lat - lat0) / dlat
    lat_idx = int(np.round(r_lat))
    if lat_idx < 0:
        lat_idx = 0
    elif lat_idx >= nlat:
        lat_idx = nlat - 1

    # Longitude
    r_lon = (lon - lon0) / dlon
    lon_idx = int(np.round(r_lon))
    lon_idx = lon_idx % nlon
    if lon_idx < 0:
        lon_idx += nlon

    return lat_idx, lon_idx


@njit
def trilinear_interpolate_uvw(
    lat,
    lon,
    level,
    lat0,
    dlat,
    lon0,
    dlon,
    nlat,
    nlon,
    uvw_grid,
    levels,
    sp_grid,
    uvw10_grid,
    wrap_lon=True,
    use_surface_winds=True,
):
    """Interpolate 3D wind components (u, v, w) trilinearly in space.

    Reads from an interleaved 4D wind array of shape (level, lat, lon, 3) so
    that (u, v, w) at each spatial corner occupy adjacent bytes in cache,
    cutting DRAM cache-line fetches by 3x compared to three separate 3D arrays.

    Handles terrain intersections by interpolating between 10-meter
    surface winds and the first above-ground pressure level when available,
    or falling back to the lowest valid above-ground horizontal wind with
    vertical velocity tapered linearly to 0 at surface pressure.

    Parameters
    ----------
    lat : float
        Parcel latitude [degrees north].
    lon : float
        Parcel longitude [degrees east].
    level : float
        Parcel pressure level [hPa].
    lat0, dlat, lon0, dlon : float
        Grid coordinates and grid cell resolutions [degrees].
    nlat, nlon : int
        Grid dimensions.
    uvw_grid : np.ndarray
        Interleaved 4D wind array (level, lat, lon, 3) holding (u [m/s], v [m/s], w [Pa/s]).
    levels : np.ndarray
        1D array of pressure levels [hPa].
    sp_grid : np.ndarray
        2D surface pressure array [hPa].
    uvw10_grid : np.ndarray
        Interleaved 3D surface wind array (lat, lon, 3) holding (u10, v10, w10).
    wrap_lon : bool, optional
        If True, wraps longitude indices cyclically (global periodic grid).
        If False, clamps longitude indices to [0, nlon - 1] (regional grid).
    use_surface_winds : bool, optional
        If True, anchors near-surface terrain interpolation to (u10, v10, w10).
        If False, uses lowest above-ground horizontal winds and tapers w to 0 at sp.

    Returns
    -------
    u_interp, v_interp, w_interp : tuple of float
        Interpolated wind components (u [m/s], v [m/s], w [Pa/s]).
    """
    r_lat = (lat - lat0) / dlat
    r_lon = (lon - lon0) / dlon

    lat_idx0 = int(np.floor(r_lat))
    lon_idx0 = int(np.floor(r_lon))
    dy = r_lat - lat_idx0
    dx = r_lon - lon_idx0

    lat_idx1 = lat_idx0 + 1
    lon_idx1 = lon_idx0 + 1

    if lat_idx0 < 0:
        lat_idx0 = 0
        dy = 0.0
    elif lat_idx0 >= nlat:
        lat_idx0 = nlat - 1
        dy = 0.0
    if lat_idx1 < 0:
        lat_idx1 = 0
        dy = 0.0
    elif lat_idx1 >= nlat:
        lat_idx1 = nlat - 1
        dy = 0.0

    if wrap_lon:
        lon_idx0 = lon_idx0 % nlon
        if lon_idx0 < 0:
            lon_idx0 += nlon
        lon_idx1 = lon_idx1 % nlon
        if lon_idx1 < 0:
            lon_idx1 += nlon
    else:
        if lon_idx0 < 0:
            lon_idx0 = 0
            dx = 0.0
        elif lon_idx0 >= nlon:
            lon_idx0 = nlon - 1
            dx = 0.0
        if lon_idx1 < 0:
            lon_idx1 = 0
            dx = 0.0
        elif lon_idx1 >= nlon:
            lon_idx1 = nlon - 1
            dx = 0.0

    lev_idx0 = 0
    lev_idx1 = 0
    dz = 0.0

    if level >= levels[0]:
        lev_idx0, lev_idx1, dz = 0, 0, 0.0
    elif level <= levels[-1]:
        lev_idx0, lev_idx1, dz = len(levels) - 1, len(levels) - 1, 0.0
    else:
        for k in range(len(levels) - 1):
            if levels[k] >= level >= levels[k + 1]:
                lev_idx0, lev_idx1 = k, k + 1
                dz = (level - levels[lev_idx0]) / (levels[lev_idx1] - levels[lev_idx0])
                break

    u000 = uvw_grid[lev_idx0, lat_idx0, lon_idx0, 0]
    u010 = uvw_grid[lev_idx0, lat_idx0, lon_idx1, 0]
    u100 = uvw_grid[lev_idx0, lat_idx1, lon_idx0, 0]
    u110 = uvw_grid[lev_idx0, lat_idx1, lon_idx1, 0]
    u001 = uvw_grid[lev_idx1, lat_idx0, lon_idx0, 0]
    u011 = uvw_grid[lev_idx1, lat_idx0, lon_idx1, 0]
    u101 = uvw_grid[lev_idx1, lat_idx1, lon_idx0, 0]
    u111 = uvw_grid[lev_idx1, lat_idx1, lon_idx1, 0]

    has_nan = (
        np.isnan(u000)
        or np.isnan(u010)
        or np.isnan(u100)
        or np.isnan(u110)
        or np.isnan(u001)
        or np.isnan(u011)
        or np.isnan(u101)
        or np.isnan(u111)
    )

    if has_nan:
        nearest_lat = int(np.round(r_lat))
        nearest_lon = int(np.round(r_lon))
        nearest_lat = min(max(nearest_lat, 0), nlat - 1)
        if wrap_lon:
            nearest_lon = nearest_lon % nlon
            if nearest_lon < 0:
                nearest_lon += nlon
        else:
            nearest_lon = min(max(nearest_lon, 0), nlon - 1)

        u_bot = uvw_grid[lev_idx0, nearest_lat, nearest_lon, 0]
        u_top = uvw_grid[lev_idx1, nearest_lat, nearest_lon, 0]
        v_bot = uvw_grid[lev_idx0, nearest_lat, nearest_lon, 1]
        v_top = uvw_grid[lev_idx1, nearest_lat, nearest_lon, 1]
        w_bot = uvw_grid[lev_idx0, nearest_lat, nearest_lon, 2]
        w_top = uvw_grid[lev_idx1, nearest_lat, nearest_lon, 2]

        local_sp = sp_grid[nearest_lat, nearest_lon]
        # Case 1: Both bounding vertical levels are above ground
        if not np.isnan(u_bot) and not np.isnan(u_top):
            return (
                u_bot * (1.0 - dz) + u_top * dz,
                v_bot * (1.0 - dz) + v_top * dz,
                w_bot * (1.0 - dz) + w_top * dz,
            )
        # Case 2: Lower level is subterranean, upper level is in the atmosphere
        if np.isnan(u_bot) and not np.isnan(u_top):
            if level <= local_sp:
                if use_surface_winds:
                    u_10 = uvw10_grid[nearest_lat, nearest_lon, 0]
                    v_10 = uvw10_grid[nearest_lat, nearest_lon, 1]
                    w_10 = uvw10_grid[nearest_lat, nearest_lon, 2]
                    if local_sp <= levels[lev_idx1]:
                        return u_10, v_10, w_10
                    dz_pbl = (local_sp - level) / (local_sp - levels[lev_idx1])
                    return (
                        u_10 * (1.0 - dz_pbl) + u_top * dz_pbl,
                        v_10 * (1.0 - dz_pbl) + v_top * dz_pbl,
                        w_10 * (1.0 - dz_pbl) + w_top * dz_pbl,
                    )
                else:
                    if local_sp <= levels[lev_idx1]:
                        return u_top, v_top, 0.0
                    dz_pbl = (local_sp - level) / (local_sp - levels[lev_idx1])
                    return u_top, v_top, w_top * dz_pbl
            return np.nan, np.nan, np.nan  # Trigger Push-To-Surface

        # Case 3: Both levels are below the surface
        if level <= local_sp:
            for k_up in range(lev_idx1, len(levels)):
                if not np.isnan(uvw_grid[k_up, nearest_lat, nearest_lon, 0]):
                    u_val = uvw_grid[k_up, nearest_lat, nearest_lon, 0]
                    v_val = uvw_grid[k_up, nearest_lat, nearest_lon, 1]
                    w_val = uvw_grid[k_up, nearest_lat, nearest_lon, 2]
                    if use_surface_winds:
                        u_10 = uvw10_grid[nearest_lat, nearest_lon, 0]
                        v_10 = uvw10_grid[nearest_lat, nearest_lon, 1]
                        w_10 = uvw10_grid[nearest_lat, nearest_lon, 2]
                        if local_sp <= levels[k_up]:
                            return u_10, v_10, w_10
                        dz_pbl = (local_sp - level) / (local_sp - levels[k_up])
                        return (
                            u_10 * (1.0 - dz_pbl) + u_val * dz_pbl,
                            v_10 * (1.0 - dz_pbl) + v_val * dz_pbl,
                            w_10 * (1.0 - dz_pbl) + w_val * dz_pbl,
                        )
                    else:
                        if local_sp <= levels[k_up]:
                            return u_val, v_val, 0.0
                        dz_pbl = (local_sp - level) / (local_sp - levels[k_up])
                        return u_val, v_val, w_val * dz_pbl
        return np.nan, np.nan, np.nan

    wx0 = 1.0 - dx
    wy0 = 1.0 - dy
    wz0 = 1.0 - dz
    w00 = wx0 * wy0
    w01 = dx * wy0
    w10 = wx0 * dy
    w11 = dx * dy

    u0 = u000 * w00 + u010 * w01 + u100 * w10 + u110 * w11
    u1 = u001 * w00 + u011 * w01 + u101 * w10 + u111 * w11

    v0 = (
        uvw_grid[lev_idx0, lat_idx0, lon_idx0, 1] * w00
        + uvw_grid[lev_idx0, lat_idx0, lon_idx1, 1] * w01
        + uvw_grid[lev_idx0, lat_idx1, lon_idx0, 1] * w10
        + uvw_grid[lev_idx0, lat_idx1, lon_idx1, 1] * w11
    )
    v1 = (
        uvw_grid[lev_idx1, lat_idx0, lon_idx0, 1] * w00
        + uvw_grid[lev_idx1, lat_idx0, lon_idx1, 1] * w01
        + uvw_grid[lev_idx1, lat_idx1, lon_idx0, 1] * w10
        + uvw_grid[lev_idx1, lat_idx1, lon_idx1, 1] * w11
    )

    w0 = (
        uvw_grid[lev_idx0, lat_idx0, lon_idx0, 2] * w00
        + uvw_grid[lev_idx0, lat_idx0, lon_idx1, 2] * w01
        + uvw_grid[lev_idx0, lat_idx1, lon_idx0, 2] * w10
        + uvw_grid[lev_idx0, lat_idx1, lon_idx1, 2] * w11
    )
    w1 = (
        uvw_grid[lev_idx1, lat_idx0, lon_idx0, 2] * w00
        + uvw_grid[lev_idx1, lat_idx0, lon_idx1, 2] * w01
        + uvw_grid[lev_idx1, lat_idx1, lon_idx0, 2] * w10
        + uvw_grid[lev_idx1, lat_idx1, lon_idx1, 2] * w11
    )

    return (
        u0 * wz0 + u1 * dz,
        v0 * wz0 + v1 * dz,
        w0 * wz0 + w1 * dz,
    )


# DOMAIN AND MASK INITIALIZATION
# -----------------------------------------


def load_regional_mask(
    mask_file, target_lats, target_lons, check_resolution=False, res_rtol=0.15
):
    """Load a 2D regional binary mask from NetCDF and align it to a 1D lat/lon grid.

    Parameters
    ----------
    mask_file : str
        Path to the NetCDF regional mask file.
    target_lats : np.ndarray
        1D array of target latitude coordinates [degrees north].
    target_lons : np.ndarray
        1D array of target longitude coordinates [degrees east].
    check_resolution : bool, optional
        If True, verifies that the mask horizontal grid spacing matches
        (target_lats, target_lons) within `res_rtol`. Default is False.
    res_rtol : float, optional
        Relative tolerance for horizontal grid resolution check. Default is 0.15.

    Returns
    -------
    np.ndarray
        2D binary float32 array of shape (len(target_lats), len(target_lons))
        with 1.0 for active source cells and 0.0 elsewhere.
    """
    with xr.open_dataset(mask_file) as ds_lsm:
        rename_dict = {}
        if "lat" in ds_lsm.coords and "latitude" not in ds_lsm.coords:
            rename_dict["lat"] = "latitude"
        elif "lat" in ds_lsm.dims and "latitude" not in ds_lsm.dims:
            rename_dict["lat"] = "latitude"

        if "lon" in ds_lsm.coords and "longitude" not in ds_lsm.coords:
            rename_dict["lon"] = "longitude"
        elif "lon" in ds_lsm.dims and "longitude" not in ds_lsm.dims:
            rename_dict["lon"] = "longitude"

        if rename_dict:
            ds_lsm = ds_lsm.rename(rename_dict)
            print(f"  -> Renamed coordinates: {rename_dict}")

        ignore_vars = ["number", "valid_time", "expver", "crs", "spatial_ref"]
        valid_vars = [v for v in ds_lsm.data_vars if v not in ignore_vars]

        if not valid_vars:
            raise ValueError(f"No valid data variables found in: {mask_file}")

        mask_var_name = valid_vars[-1]
        print(f"  -> Mask variable detected: '{mask_var_name}'")
        land_mask_xr = ds_lsm[mask_var_name].load().squeeze(drop=True)

    if "latitude" not in land_mask_xr.dims or "longitude" not in land_mask_xr.dims:
        raise ValueError(
            f"Mask '{mask_file}' must have 1D 'lat'/'latitude' and 'lon'/'longitude' dimensions, "
            f"got {land_mask_xr.dims}."
        )

    if land_mask_xr.longitude.max() > 180:
        land_mask_xr = land_mask_xr.assign_coords(
            longitude=(((land_mask_xr.longitude + 180) % 360) - 180)
        )

    land_mask_xr = land_mask_xr.sortby("latitude").sortby("longitude")

    if check_resolution:
        mask_lats = land_mask_xr.latitude.values
        mask_lons = land_mask_xr.longitude.values
        if len(mask_lats) < 2 or len(mask_lons) < 2:
            raise ValueError(
                f"Mask '{mask_file}' has fewer than 2 grid points along lat or lon."
            )
        dlat_mask = float(np.abs(np.median(np.diff(mask_lats))))
        dlon_mask = float(np.abs(np.median(np.diff(mask_lons))))
        dlat_target = float(np.abs(target_lats[1] - target_lats[0]))
        dlon_target = float(np.abs(target_lons[1] - target_lons[0]))

        if (
            abs(dlat_mask - dlat_target) / dlat_target > res_rtol
            or abs(dlon_mask - dlon_target) / dlon_target > res_rtol
        ):
            raise ValueError(
                f"Resolution mismatch for mask '{mask_file}': "
                f"mask spacing is ({dlat_mask:.5f}, {dlon_mask:.5f}) deg, "
                f"expected ({dlat_target:.5f}, {dlon_target:.5f}) deg."
            )

    land_mask_xr = land_mask_xr.fillna(0.0)
    mask_array_xr = land_mask_xr.interp(
        latitude=target_lats, longitude=target_lons, method="nearest"
    ).transpose("latitude", "longitude")

    mask_array = mask_array_xr.values
    mask_array = np.nan_to_num(mask_array, nan=0.0)
    mask_array = np.where(mask_array > 0.0, 1.0, 0.0).astype(np.float32)

    return mask_array


# CORE TRACKING FUNCTIONS
# -----------------------------------------


def create_parcels_mask_stochastic(
    mask,
    parcel_start_time,
    delta_t_sec,
    m,
    parcels_per_mm,
    forward_tracking,
    parcel_data_columns,
    current_id_counter=None,
    start_from_surface=False,
    single_point_coords=None,
    ref_timestamp=0.0,
):
    """Generate and initialize new parcels.
    Implements a Monte Carlo spatial allocation scheme where parcel emission
    probability is proportional to local cell moisture volume.

    Parameters
    ----------
    mask : np.ndarray
        2D spatial binary mask [lat, lon] defining the release region.
    parcel_start_time : datetime
        Emission timestamp.
    delta_t_sec : float
        Emission time interval in seconds (typically 3600.0).
    m : Meteo
        Atmospheric data container holding active meteorological fields.
    parcels_per_mm : float
        Parcel release density per mm of globally averaged flux depth.
    forward_tracking : bool
        True for forward tracking (forced by Evaporation); False for backward (Precipitation).
    parcel_data_columns : list of str
        Definitions of parcel columns.
    current_id_counter : int, optional
        Starting unique integer ID for tracking.
    start_from_surface : bool, optional
        If True, initializes parcels at local surface pressure; otherwise,
        samples vertically based on specific humidity.
    single_point_coords : tuple of float, optional
        Coordinates (lat, lon) if simulating an explicit point source.
    ref_timestamp : float, optional
        Reference Unix timestamp [s] subtracted from stored parcel times to
        preserve float32 sub-second precision. Default is 0.0.

    Returns
    -------
    np.ndarray
        2D array of newly emitted parcels of shape (num_parcels, 14).
    """

    moisture_flux = m.E if forward_tracking else m.P
    moisture_flux = np.nan_to_num(moisture_flux, nan=0.0)

    if m.surface_areas is None:
        raise ValueError("m.surface_areas not computed.")

    weighted_prob = (
        moisture_flux.astype(np.float64)
        * mask.astype(np.float64)
        * m.surface_areas.astype(np.float64)
    )  # [mm * m^2 / s]

    total_prob = float(np.sum(weighted_prob, dtype=np.float64))
    if total_prob == 0.0:
        return np.empty((0, len(parcel_data_columns)), dtype=np.float32)

    total_volume_released = total_prob * delta_t_sec
    total_mask_area = float(np.sum(mask * m.surface_areas, dtype=np.float64))

    if total_mask_area > 0:
        average_depth_mm = total_volume_released / total_mask_area
    else:
        average_depth_mm = 0

    num_parcels = int(average_depth_mm * parcels_per_mm)
    if num_parcels == 0:
        return np.empty((0, len(parcel_data_columns)), dtype=np.float32)

    norm_mask = (weighted_prob / total_prob).flatten().astype(np.float64, copy=False)
    norm_mask /= np.sum(norm_mask, dtype=np.float64)
    flat_indices = np.random.choice(norm_mask.size, num_parcels, p=norm_mask)
    lat_indices, lon_indices = np.unravel_index(flat_indices, weighted_prob.shape)

    if single_point_coords is not None:
        # TRUE POINT SOURCE
        start_lats = np.full(num_parcels, single_point_coords[0], dtype=np.float32)
        start_lons = np.full(num_parcels, single_point_coords[1], dtype=np.float32)
    else:
        # AREA SOURCE
        dlat_cell = np.abs(m.dlat_deg)
        dlon_cell = np.abs(m.dlon_deg)
        start_lats = m.lats[lat_indices] + (
            (np.random.random(num_parcels) - 0.5) * dlat_cell
        )
        start_lons = m.lons[lon_indices] + (
            (np.random.random(num_parcels) - 0.5) * dlon_cell
        )
        start_lats, start_lons = _wrap_release_coords(start_lats, start_lons)

    if forward_tracking and start_from_surface:
        start_levels = m.sp[lat_indices, lon_indices]
    else:
        start_levels = sample_vertical_levels_numba(
            lat_indices, lon_indices, m.q, m.levels, m.dp, m.sp, m.q2
        )

    parcel_moisture = total_volume_released / num_parcels

    rel_time = parcel_start_time.timestamp() - ref_timestamp
    parcels = np.zeros(
        (num_parcels, len(parcel_data_columns)), dtype=np.float32
    )  # Parcel State Vector Definition (Array shape: [N, 14])
    parcels[:, 0] = start_lats  # Latitude [degrees north]
    parcels[:, 1] = start_lons  # Longitude [degrees east, -180 to 180]
    parcels[:, 2] = start_levels  # Pressure level [hPa]
    parcels[:, 3] = parcel_moisture  # Current moisture content [mm * m^2 or kg]
    parcels[:, 4] = parcel_moisture  # Initial Moisture at release
    parcels[:, 5] = rel_time  # Current tracking time relative to ref_timestamp [s]
    parcels[:, 6] = rel_time  # Release time relative to ref_timestamp [s]
    parcels[:, 7] = start_lats  # Initial release latitude [degrees north]
    parcels[:, 8] = start_lons  # Initial release longitude [degrees east]
    parcels[:, 9] = lat_indices  # Current grid latitude index [integer as float]
    parcels[:, 10] = lon_indices  # Current grid longitude index [integer as float]
    parcels[:, 11] = 1.0  # Parcel status [1.0 = Active, 0.0 = Inactive/Terminated]

    if len(parcel_data_columns) >= 13 and current_id_counter is not None:
        new_ids = np.arange(
            current_id_counter, current_id_counter + num_parcels, dtype=np.float32
        )
        parcels[:, 12] = new_ids  # Unique parcel identifier [float ID]
        # Column 13: Moisture allocated during current time step [mm * m^2 or kg]

    return parcels


@njit(parallel=True)
def sample_vertical_levels_numba(lat_indices, lon_indices, q, levels, dp, sp, q2):
    """Sample vertical starting pressure levels in parallel for a batch of parcels.

    Parameters
    ----------
    lat_indices : np.ndarray
        1D integer array of grid latitude indices.
    lon_indices : np.ndarray
        1D integer array of grid longitude indices.
    q : np.ndarray
        3D specific moisture array (level, lat, lon) [kg/kg].
    levels : np.ndarray
        1D array of pressure levels [hPa].
    dp : np.ndarray
        1D array of vertical layer thicknesses [hPa].
    sp : np.ndarray
        2D surface pressure array [hPa].
    q2 : np.ndarray
        2D near-surface (2 m) specific humidity array [kg/kg].

    Returns
    -------
    np.ndarray
        1D float64 array of sampled starting pressure levels [hPa].
    """
    n = len(lat_indices)
    start_levels = np.empty(n, dtype=np.float64)
    for i in prange(n):
        la_idx = lat_indices[i]
        lo_idx = lon_indices[i]
        start_levels[i] = get_starting_level_numba(
            q[:, la_idx, lo_idx],
            levels,
            dp,
            sp[la_idx, lo_idx],
            q2[la_idx, lo_idx],
            current_level=-999.0,
        )
    return start_levels


def initialize_atmosphere_tcw_fractional(
    mask,
    parcel_start_time,
    m,
    parcels_per_mm,
    parcel_data_columns,
    current_id_counter=None,
    single_point_coords=None,
    ref_timestamp=0.0,
):
    """Initialize the atmosphere instantaneously using ERA5 Total Column Water (Domain-Filling).

    Replaces the multi-week initialization period in Validation Mode by releasing an
    instantaneous cohort of active parcels distributed horizontally in proportion to
    local Total Column Water (PW) volume and vertically in proportion to the column
    moisture profile (q * dp).

    Parameters
    ----------
    mask : np.ndarray
        2D spatial binary mask [lat, lon] defining the initialization domain.
    parcel_start_time : datetime
        Initialization timestamp (boundary of the validation window).
    m : Meteo
        Atmospheric data container holding active meteorological fields at `parcel_start_time`.
    parcels_per_mm : float
        Parcel release density per mm of mask-averaged column water depth.
    parcel_data_columns : list of str
        Definitions of parcel state vector columns.
    current_id_counter : int, optional
        Starting unique integer ID for trajectory tracking.
    single_point_coords : tuple of float, optional
        Coordinates (lat, lon) if simulating an explicit point source.
    ref_timestamp : float, optional
        Reference Unix timestamp [s] subtracted from stored parcel times to
        preserve float32 sub-second precision. Default is 0.0.

    Returns
    -------
    np.ndarray
        2D array of initialized parcels of shape (num_parcels, 14).
    """
    tcw_mm = np.maximum(np.nan_to_num(m.PW, nan=0.0), 0.0)

    if m.surface_areas is None:
        raise ValueError("m.surface_areas not computed.")

    if single_point_coords is not None:
        mask_local = np.zeros_like(mask)
        sp_lat_idx, sp_lon_idx = get_grid_indices_regular(
            single_point_coords[0],
            single_point_coords[1],
            m.lat0,
            m.dlat_deg,
            m.lon0,
            m.dlon_deg,
            m.nlat,
            m.nlon,
        )
        mask_local[sp_lat_idx, sp_lon_idx] = 1.0
    else:
        mask_local = mask

    weighted_prob = (
        tcw_mm.astype(np.float64)
        * mask_local.astype(np.float64)
        * m.surface_areas.astype(np.float64)
    )  # [mm * m^2]
    total_volume_tcw = float(np.sum(weighted_prob, dtype=np.float64))

    if total_volume_tcw == 0.0:
        return np.empty((0, len(parcel_data_columns)), dtype=np.float32)

    total_mask_area = float(np.sum(mask_local * m.surface_areas, dtype=np.float64))
    average_depth_mm = (
        (total_volume_tcw / total_mask_area) if total_mask_area > 0 else 0.0
    )
    num_parcels = int(average_depth_mm * parcels_per_mm)

    if num_parcels == 0:
        return np.empty((0, len(parcel_data_columns)), dtype=np.float32)

    norm_mask = (weighted_prob / total_volume_tcw).flatten().astype(np.float64, copy=False)
    norm_mask /= np.sum(norm_mask, dtype=np.float64)
    flat_indices = np.random.choice(norm_mask.size, num_parcels, p=norm_mask)
    lat_indices, lon_indices = np.unravel_index(flat_indices, weighted_prob.shape)

    if single_point_coords is not None:
        start_lats = np.full(num_parcels, single_point_coords[0], dtype=np.float32)
        start_lons = np.full(num_parcels, single_point_coords[1], dtype=np.float32)
    else:
        dlat_cell = np.abs(m.dlat_deg)
        dlon_cell = np.abs(m.dlon_deg)
        start_lats = m.lats[lat_indices] + (
            (np.random.random(num_parcels) - 0.5) * dlat_cell
        )
        start_lons = m.lons[lon_indices] + (
            (np.random.random(num_parcels) - 0.5) * dlon_cell
        )
        start_lats, start_lons = _wrap_release_coords(start_lats, start_lons)

    # Sample vertical starting levels across the full airborne moisture column
    start_levels = sample_vertical_levels_numba(
        lat_indices, lon_indices, m.q, m.levels, m.dp, m.sp, m.q2
    )

    parcel_moisture = total_volume_tcw / num_parcels

    rel_time = parcel_start_time.timestamp() - ref_timestamp
    parcels = np.zeros((num_parcels, len(parcel_data_columns)), dtype=np.float32)
    parcels[:, 0] = start_lats
    parcels[:, 1] = start_lons
    parcels[:, 2] = start_levels
    parcels[:, 3] = parcel_moisture
    parcels[:, 4] = parcel_moisture
    parcels[:, 5] = rel_time
    parcels[:, 6] = rel_time
    parcels[:, 7] = start_lats
    parcels[:, 8] = start_lons
    parcels[:, 9] = lat_indices
    parcels[:, 10] = lon_indices
    parcels[:, 11] = 1.0  # Active parcel

    if len(parcel_data_columns) >= 13 and current_id_counter is not None:
        new_ids = np.arange(
            current_id_counter, current_id_counter + num_parcels, dtype=np.float32
        )
        parcels[:, 12] = new_ids

    return parcels


@njit(parallel=True)
def run_advection_step(
    parcels,
    dt_sec,
    uvw,
    uvw10,
    q,
    q2_grid,
    sp_grid,
    levels,
    dp,
    dlat_m,
    dlon_m,
    forward,
    lat0,
    dlat_deg,
    lon0,
    dlon_deg,
    nlat,
    nlon,
    use_mixing,
    mixing_timescale,
    use_spatial_interpolation=True,
):
    """Advect active parcels using 3D wind fields and apply stochastic vertical mixing.

    Parameters
    ----------
    parcels : np.ndarray
        Global 2D parcel state array.
    dt_sec : float
        Advection integration time step [seconds].
    uvw : np.ndarray
        Interleaved 4D wind array of shape (nlev, nlat, nlon, 3) holding (u, v, w).
    uvw10 : np.ndarray
        Interleaved 3D surface wind array of shape (nlat, nlon, 3) holding (u10, v10, w10).
    dlat_m, dlon_m : np.ndarray
        Metric conversion arrays for latitude/longitude cell dimensions [meters].
    forward : bool
        True for forward advection; False for backward advection (winds inverted).
    use_mixing : bool
        Whether to enable stochastic vertical mixing.
    mixing_timescale : float
        Characteristic vertical mixing timescale [seconds] (e.g., 86400.0 for daily).
    use_spatial_interpolation : bool, optional
        If True, uses 3D trilinear wind interpolation with 10 m PBL anchoring.
        If False, uses nearest-grid-cell wind lookup.

    """
    n = parcels.shape[0]
    LAT, LON, LEV, TIME, STATUS = 0, 1, 2, 5, 11
    min_level = float(levels[len(levels) - 1])

    for i in prange(n):
        if parcels[i, STATUS] == 0.0:
            continue

        lat = parcels[i, LAT]
        lon = parcels[i, LON]
        level = parcels[i, LEV]

        lat_idx, lon_idx = get_grid_indices_regular(
            lat, lon, lat0, dlat_deg, lon0, dlon_deg, nlat, nlon
        )

        if use_spatial_interpolation:
            u_p, v_p, w_p = trilinear_interpolate_uvw(
                lat,
                lon,
                level,
                lat0,
                dlat_deg,
                lon0,
                dlon_deg,
                nlat,
                nlon,
                uvw,
                levels,
                sp_grid,
                uvw10,
                True,
                True,
            )

            # Push to surface if parcel is below terrain
            if np.isnan(u_p):
                for k in range(len(levels)):
                    if not np.isnan(uvw[k, lat_idx, lon_idx, 0]):
                        level = float(levels[k])

                        u_p, v_p, w_p = trilinear_interpolate_uvw(
                            lat,
                            lon,
                            level,
                            lat0,
                            dlat_deg,
                            lon0,
                            dlon_deg,
                            nlat,
                            nlon,
                            uvw,
                            levels,
                            sp_grid,
                            uvw10,
                            True,
                            True,
                        )
                        break
        else:
            lev_idx = get_nearest_level_index(level, levels)
            u_p = uvw[lev_idx, lat_idx, lon_idx, 0]

            # Push to surface if parcel is below terrain
            if np.isnan(u_p):
                for k in range(len(levels)):
                    if not np.isnan(uvw[k, lat_idx, lon_idx, 0]):
                        lev_idx = k
                        u_p = uvw[lev_idx, lat_idx, lon_idx, 0]
                        break

            v_p = uvw[lev_idx, lat_idx, lon_idx, 1]
            w_p = uvw[lev_idx, lat_idx, lon_idx, 2]

        if np.isnan(u_p):
            u_p = 0.0
        if np.isnan(v_p):
            v_p = 0.0
        if np.isnan(w_p):
            w_p = 0.0

        if not forward:
            u_p = -u_p
            v_p = -v_p
            w_p = -w_p

        # Advection
        lon += u_p * dt_sec / dlon_m[lat_idx]
        lat += v_p * dt_sec / dlat_m[lat_idx]
        level += w_p * dt_sec / 100.0

        if lat > 90:
            lat = 180 - lat
            lon += 180
        if lat < -90:
            lat = -180 - lat
            lon += 180
        lon = ((lon + 180) % 360) - 180

        if level < min_level:
            level = min_level

        li_new, loi_new = get_grid_indices_regular(
            lat, lon, lat0, dlat_deg, lon0, dlon_deg, nlat, nlon
        )

        local_sp = sp_grid[li_new, loi_new]
        if level > local_sp:
            level = local_sp  # Clamp to surface (orographic boundary)

        if use_mixing:
            if np.random.random() < (dt_sec / mixing_timescale):
                level = float(
                    get_starting_level_numba(
                        q[:, li_new, loi_new],
                        levels,
                        dp,
                        sp_grid[li_new, loi_new],
                        q2_grid[li_new, loi_new],
                        current_level=level,
                    )
                )

        parcels[i, LAT] = lat
        parcels[i, LON] = lon
        parcels[i, LEV] = level
        parcels[i, TIME] += dt_sec if forward else -dt_sec

    return


@njit(parallel=True)
def aggregate_cell_moisture(
    parcels, lat0, dlat_deg, lon0, dlon_deg, nlat, nlon, thread_maps
):
    """Aggregate total moisture of all active parcels over each grid column in parallel.

    Reconstructs the 2D Lagrangian Total Column Water (TCW) using disjoint
    chunk-private 2D accumulators in `thread_maps` to avoid write-write races.

    Parameters
    ----------
    parcels : np.ndarray
        Global 2D parcel state array.
    lat0, dlat_deg, lon0, dlon_deg : float
        Grid origin and spacing [degrees].
    nlat, nlon : int
        Grid dimensions.
    thread_maps : np.ndarray
        Pre-allocated scratch buffer of shape (n_chunks, nlat, nlon), dtype float64.

    Returns
    -------
    np.ndarray
        2D grid of aggregated moisture [nlat, nlon], dtype float64.
    """
    n = parcels.shape[0]
    n_chunks = thread_maps.shape[0]
    LAT, LON, MST, STATUS = 0, 1, 3, 11
    chunk_size = (n + n_chunks - 1) // n_chunks

    # Phase 1: each chunk accumulates its disjoint parcel slice into its private 2D grid
    for c in prange(n_chunks):
        for r in range(nlat):
            for col in range(nlon):
                thread_maps[c, r, col] = 0.0

        start = c * chunk_size
        if start < n:
            end = start + chunk_size
            if end > n:
                end = n
            for i in range(start, end):
                if parcels[i, STATUS] == 0.0:
                    continue

                lat = parcels[i, LAT]
                lon = parcels[i, LON]
                moisture = parcels[i, MST]
                li, loi = get_grid_indices_regular(
                    lat, lon, lat0, dlat_deg, lon0, dlon_deg, nlat, nlon
                )
                thread_maps[c, li, loi] += moisture

    # Phase 2: reduce chunk grids into output map across disjoint latitude rows
    sum_moisture = np.empty((nlat, nlon), dtype=np.float64)
    for r in prange(nlat):
        for col in range(nlon):
            s = 0.0
            for c in range(n_chunks):
                s += thread_maps[c, r, col]
            sum_moisture[r, col] = s

    return sum_moisture


@njit(parallel=True)
def aggregate_moisture_and_density(
    parcels,
    lat0,
    dlat_deg,
    lon0,
    dlon_deg,
    nlat,
    nlon,
    levels,
    thread_maps,
    thread_count_2d,
    thread_count_zonal,
    thread_mst_zonal,
):
    """Fused race-free aggregation of 2D TCW, 2D parcel count, and (level, lat) vertical density.

    Preserves the exact chunk-reduction order of ``aggregate_cell_moisture`` so the
    returned ``sum_moisture`` is bit-identical, while additionally accumulating:
      - ``count_2d`` (nlat, nlon): active parcel count per grid column.
      - ``count_zonal`` (nlev, nlat): active parcel count per (pressure level, latitude).
      - ``mst_zonal`` (nlev, nlat): active parcel moisture [mm * m^2] per (pressure level, latitude).
    """
    n = parcels.shape[0]
    n_chunks = thread_maps.shape[0]
    nlev = len(levels)
    LAT, LON, LEV, MST, STATUS = 0, 1, 2, 3, 11
    chunk_size = (n + n_chunks - 1) // n_chunks

    for c in prange(n_chunks):
        for r in range(nlat):
            for col in range(nlon):
                thread_maps[c, r, col] = 0.0
                thread_count_2d[c, r, col] = 0
        for k in range(nlev):
            for r in range(nlat):
                thread_count_zonal[c, k, r] = 0
                thread_mst_zonal[c, k, r] = 0.0

        start = c * chunk_size
        if start < n:
            end = start + chunk_size
            if end > n:
                end = n
            for i in range(start, end):
                if parcels[i, STATUS] == 0.0:
                    continue

                lat = parcels[i, LAT]
                lon = parcels[i, LON]
                lev = parcels[i, LEV]
                moisture = parcels[i, MST]
                li, loi = get_grid_indices_regular(
                    lat, lon, lat0, dlat_deg, lon0, dlon_deg, nlat, nlon
                )
                k = get_nearest_level_index(lev, levels)
                thread_maps[c, li, loi] += moisture
                thread_count_2d[c, li, loi] += 1
                thread_count_zonal[c, k, li] += 1
                thread_mst_zonal[c, k, li] += moisture

    sum_moisture = np.empty((nlat, nlon), dtype=np.float64)
    count_2d = np.empty((nlat, nlon), dtype=np.float64)
    for r in prange(nlat):
        for col in range(nlon):
            s_m = 0.0
            s_c = 0
            for c in range(n_chunks):
                s_m += thread_maps[c, r, col]
                s_c += thread_count_2d[c, r, col]
            sum_moisture[r, col] = s_m
            count_2d[r, col] = np.float64(s_c)

    count_zonal = np.empty((nlev, nlat), dtype=np.float64)
    mst_zonal = np.empty((nlev, nlat), dtype=np.float64)
    for kl in prange(nlev * nlat):
        k = kl // nlat
        r = kl - k * nlat
        s_cz = 0
        s_mz = 0.0
        for c in range(n_chunks):
            s_cz += thread_count_zonal[c, k, r]
            s_mz += thread_mst_zonal[c, k, r]
        count_zonal[k, r] = np.float64(s_cz)
        mst_zonal[k, r] = s_mz

    return sum_moisture, count_2d, count_zonal, mst_zonal


@njit(parallel=True)
def accumulate_era5_zonal_moisture(q, dp, sp, levels, surface_areas):
    """Compute ERA5 above-ground layer water-vapor volume [mm * m^2] binned by (level, lat).

    Uses the identical above-ground pressure clipping (levels[k] <= sp, clipped at
    actual_P_bot = min(sp, level + dp/2)) as ``get_starting_level_numba``, converted
    hydrostatically via ``q * dp_eff [Pa] / g`` [kg/m^2 == mm] * ``surface_areas`` [m^2].
    """
    nlev, nlat, nlon = q.shape
    out = np.zeros((nlev, nlat), dtype=np.float64)
    inv_g_hpa = 100.0 / 9.80665

    for kl in prange(nlev * nlat):
        k = kl // nlat
        i = kl - k * nlat
        lev_k = np.float64(levels[k])
        half_dp = np.float64(dp[k]) * 0.5
        p_top = lev_k - half_dp
        p_bot = lev_k + half_dp
        row_sum = 0.0
        for j in range(nlon):
            qk = np.float64(q[k, i, j])
            if not np.isnan(qk) and qk > 0.0:
                sp_val = np.float64(sp[i, j])
                if lev_k <= sp_val:
                    actual_p_bot = sp_val if sp_val < p_bot else p_bot
                    if actual_p_bot > p_top:
                        dp_eff = actual_p_bot - p_top
                        row_sum += (
                            qk * dp_eff * inv_g_hpa * np.float64(surface_areas[i, j])
                        )
        out[k, i] = row_sum
    return out


def compute_stat_grid_areas(lats, lons):
    """Compute spherical grid-cell areas [m^2] matching post-processing statistics.

    Leaves the two degenerate single-point pole rows (lat = +/-90 deg) unclipped
    (sin(90.125) == sin(89.875) -> area == 0.0) so online hourly skill metrics match
    post-processing scripts to machine precision.
    """
    R = 6371000.0
    lats_np = np.asarray(lats, dtype=np.float64)
    lons_np = np.asarray(lons, dtype=np.float64)

    lat_b = np.zeros(len(lats_np) + 1, dtype=np.float64)
    lat_b[1:-1] = 0.5 * (lats_np[:-1] + lats_np[1:])
    lat_b[0] = lats_np[0] - 0.5 * (lats_np[1] - lats_np[0])
    lat_b[-1] = lats_np[-1] + 0.5 * (lats_np[-1] - lats_np[-2])
    d_sin_lat = np.abs(np.sin(np.radians(lat_b[1:])) - np.sin(np.radians(lat_b[:-1])))

    lon_b = np.zeros(len(lons_np) + 1, dtype=np.float64)
    lon_b[1:-1] = 0.5 * (lons_np[:-1] + lons_np[1:])
    lon_b[0] = lons_np[0] - 0.5 * (lons_np[1] - lons_np[0])
    lon_b[-1] = lons_np[-1] + 0.5 * (lons_np[-1] - lons_np[-2])
    d_lon = np.abs(np.radians(lon_b[1:]) - np.radians(lon_b[:-1]))

    return np.ascontiguousarray(
        (R**2) * d_sin_lat[:, None] * d_lon[None, :], dtype=np.float64
    )


@njit
def compute_area_weighted_metrics_numba(
    sim_vol, obs_vol, stat_area_m2, obs_threshold=1e-4
):
    """Compute exact area-weighted (r, RMSE, MAE, KGE, vol_sim_km3, vol_obs_km3, dV_pct).

    Both ``sim_vol`` and ``obs_vol`` are 2D grids in ``mm * m^2`` (1 km^3 = 1e12 mm * m^2).
    Evaluates depth [mm] metrics over all cells with ``stat_area_m2 > 1e-6`` and
    ``obs_mm > obs_threshold`` (default ``1e-4`` mm, safely above ERA5 GRIB ``int16``
    zero-packing floor ``~1.86e-6`` mm while retaining all real precipitation/evaporation
    and TCW cells) using two-pass centered variance for full float64 precision.
    """
    nlat, nlon = sim_vol.shape
    ws = 0.0
    sum_ws = 0.0
    sum_wo = 0.0
    vol_sim = 0.0
    vol_obs = 0.0

    for i in range(nlat):
        for j in range(nlon):
            sv_raw = np.float64(sim_vol[i, j])
            ov_raw = np.float64(obs_vol[i, j])
            if np.isnan(sv_raw):
                sv_raw = 0.0
            if np.isnan(ov_raw):
                ov_raw = 0.0
            vol_sim += sv_raw
            vol_obs += ov_raw
            a = stat_area_m2[i, j]
            if a <= 1e-6:
                continue
            o_mm = ov_raw / a
            if o_mm > obs_threshold:
                s_mm = sv_raw / a
                ws += a
                sum_ws += a * s_mm
                sum_wo += a * o_mm

    vol_sim_km3 = vol_sim * 1e-12
    vol_obs_km3 = vol_obs * 1e-12
    dv_pct = (
        ((vol_sim_km3 - vol_obs_km3) / vol_obs_km3) * 100.0
        if vol_obs_km3 > 0.0
        else np.nan
    )

    if ws <= 0.0:
        return np.nan, np.nan, np.nan, np.nan, vol_sim_km3, vol_obs_km3, dv_pct

    ms = sum_ws / ws
    mo = sum_wo / ws

    cov = 0.0
    var_s = 0.0
    var_o = 0.0
    mse = 0.0
    mae = 0.0

    for i in range(nlat):
        for j in range(nlon):
            a = stat_area_m2[i, j]
            if a <= 1e-6:
                continue
            ov_raw = np.float64(obs_vol[i, j])
            if np.isnan(ov_raw):
                continue
            o_mm = ov_raw / a
            if o_mm > obs_threshold:
                sv_raw = np.float64(sim_vol[i, j])
                if np.isnan(sv_raw):
                    sv_raw = 0.0
                s_mm = sv_raw / a
                ds = s_mm - ms
                do = o_mm - mo
                diff = s_mm - o_mm
                cov += a * ds * do
                var_s += a * ds * ds
                var_o += a * do * do
                mse += a * diff * diff
                mae += a * abs(diff)

    ss = np.sqrt(var_s / ws) if var_s > 0.0 else 0.0
    so = np.sqrt(var_o / ws) if var_o > 0.0 else 0.0
    r = (cov / (ws * ss * so)) if (ss > 0.0 and so > 0.0) else np.nan
    rmse = np.sqrt(mse / ws)
    mae_val = mae / ws

    if not np.isnan(r) and so > 0.0 and mo != 0.0:
        alpha = ss / so
        beta = ms / mo
        kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    else:
        kge = np.nan

    return r, rmse, mae_val, kge, vol_sim_km3, vol_obs_km3, dv_pct


@njit(parallel=True)
def run_budget_step(parcels, fraction_grid, lat0, dlat_deg, lon0, dlon_deg, nlat, nlon):
    """Apply the Dirmeyer and Brubaker (1999) moisture allocation scheme.

    Fractionally partitions moisture based on local surface flux ratios.

    Parameters
    ----------
    fraction_grid : np.ndarray
        2D array of allocation fractions (e.g., P / TCW or ET / TCW).

    """
    n = parcels.shape[0]
    LAT, LON, MST, CLAT, CLON, STATUS, ALLOC = 0, 1, 3, 9, 10, 11, 13

    for i in prange(n):
        if parcels[i, STATUS] == 0.0:
            continue

        lat = parcels[i, LAT]
        lon = parcels[i, LON]
        moisture = parcels[i, MST]

        li, loi = get_grid_indices_regular(
            lat, lon, lat0, dlat_deg, lon0, dlon_deg, nlat, nlon
        )

        frac = fraction_grid[li, loi]

        allocated = moisture * frac
        moisture -= allocated

        parcels[i, MST] = moisture
        parcels[i, ALLOC] = allocated
        parcels[i, CLAT] = li
        parcels[i, CLON] = loi
    return


@njit(parallel=True)
def accumulate_deposition(parcels, output_map, thread_maps):
    """Accumulate allocated moisture from active parcels onto the output grid in parallel.

    Uses disjoint parcel chunks writing to chunk-private 2D grids in `thread_maps`,
    followed by a row-parallel reduction into `output_map`, guaranteeing zero race
    conditions across threads.

    Parameters
    ----------
    parcels : np.ndarray
        Global 2D parcel state array.
    output_map : np.ndarray
        2D output accumulator array [nlat, nlon], dtype float64.
    thread_maps : np.ndarray
        Pre-allocated scratch buffer of shape (n_chunks, nlat, nlon), dtype float64.
    """
    n = parcels.shape[0]
    n_chunks = thread_maps.shape[0]
    nlat, nlon = output_map.shape
    CLAT, CLON, STATUS, ALLOC = 9, 10, 11, 13
    chunk_size = (n + n_chunks - 1) // n_chunks

    # Phase 1: parallel scatter into chunk-private 2D accumulators
    for c in prange(n_chunks):
        for r in range(nlat):
            for col in range(nlon):
                thread_maps[c, r, col] = 0.0

        start = c * chunk_size
        if start < n:
            end = start + chunk_size
            if end > n:
                end = n
            for i in range(start, end):
                status = parcels[i, STATUS]
                if status == 0.0:
                    continue

                amount = parcels[i, ALLOC]
                if amount > 0.0:
                    if status == 1.0:
                        li = int(parcels[i, CLAT])
                        loi = int(parcels[i, CLON])
                        thread_maps[c, li, loi] += amount
                    parcels[i, ALLOC] = 0.0

    # Phase 2: row-parallel reduction into output_map
    for r in prange(nlat):
        for col in range(nlon):
            s = 0.0
            for c in range(n_chunks):
                s += thread_maps[c, r, col]
            output_map[r, col] += s


@njit(parallel=True)
def _prep_2d_core_numba(
    sp_out,
    pw_out,
    e_out,
    p_out,
    sp0,
    sp1,
    pw0,
    pw1,
    e_flux,
    p_flux,
    wt0,
    wt1,
    is_exact,
    use_sp,
):
    """Update active 2D core fields (sp, PW, E, P) in-place with zero heap allocations."""
    nlat, nlon = pw_out.shape
    c100 = np.float32(100.0)
    c1000 = np.float32(1000.0)
    c3600 = np.float32(3600.0)
    zero = np.float32(0.0)
    nan32 = np.float32(np.nan)

    for i in prange(nlat):
        for j in range(nlon):
            if is_exact:
                if use_sp:
                    sp_out[i, j] = sp0[i, j] / c100
                pw_out[i, j] = pw0[i, j]
            else:
                if use_sp:
                    sp_out[i, j] = (sp0[i, j] * wt0 + sp1[i, j] * wt1) / c100
                pw_out[i, j] = pw0[i, j] * wt0 + pw1[i, j] * wt1

            ev = e_flux[i, j]
            if np.isnan(ev):
                e_out[i, j] = nan32
            elif ev < zero:
                e_out[i, j] = (-ev * c1000) / c3600
            else:
                e_out[i, j] = zero

            pv = p_flux[i, j]
            if np.isnan(pv):
                p_out[i, j] = nan32
            elif pv > zero:
                p_out[i, j] = (pv * c1000) / c3600
            else:
                p_out[i, j] = zero


@njit(parallel=True)
def _prep_2d_surface_interp_numba(
    uvw10_out,
    q2_out,
    u10_0,
    u10_1,
    v10_0,
    v10_1,
    d2m_0,
    d2m_1,
    sp,
    wt0,
    wt1,
    is_exact,
):
    """Update active interleaved 2D surface-anchor fields (uvw10, q2) in-place."""
    nlat, nlon = q2_out.shape
    c100 = np.float32(100.0)

    for i in prange(nlat):
        for j in range(nlon):
            if is_exact:
                uvw10_out[i, j, 0] = u10_0[i, j]
                uvw10_out[i, j, 1] = v10_0[i, j]
                d2m_val = d2m_0[i, j]
            else:
                uvw10_out[i, j, 0] = u10_0[i, j] * wt0 + u10_1[i, j] * wt1
                uvw10_out[i, j, 1] = v10_0[i, j] * wt0 + v10_1[i, j] * wt1
                d2m_val = d2m_0[i, j] * wt0 + d2m_1[i, j] * wt1

            q2_out[i, j] = np.float32(
                compute_specific_humidity_surface(d2m_val, sp[i, j] * c100)
            )


@njit(parallel=True)
def _prep_3d_fields_numba(
    uvw_out,
    q_out,
    u0,
    u1,
    v0,
    v1,
    w0_arr,
    w1_arr,
    q0,
    q1,
    sp,
    levels,
    wt0,
    wt1,
    is_exact,
    use_sp,
    use_w=True,
):
    """Interpolate 3D wind/humidity fields into interleaved uvw_out and q_out with underground NaN mask."""
    nlev, nlat, nlon = q_out.shape
    nan32 = np.float32(np.nan)
    zero32 = np.float32(0.0)

    for kl in prange(nlev * nlat):
        k = kl // nlat
        i = kl - k * nlat
        lev_k = np.float64(levels[k])

        if is_exact:
            for j in range(nlon):
                if use_sp and lev_k > np.float64(sp[i, j]):
                    uvw_out[k, i, j, 0] = nan32
                    uvw_out[k, i, j, 1] = nan32
                    uvw_out[k, i, j, 2] = nan32
                    q_out[k, i, j] = nan32
                else:
                    uvw_out[k, i, j, 0] = u0[k, i, j]
                    uvw_out[k, i, j, 1] = v0[k, i, j]
                    uvw_out[k, i, j, 2] = w0_arr[k, i, j] if use_w else zero32
                    q_out[k, i, j] = q0[k, i, j]
        else:
            for j in range(nlon):
                if use_sp and lev_k > np.float64(sp[i, j]):
                    uvw_out[k, i, j, 0] = nan32
                    uvw_out[k, i, j, 1] = nan32
                    uvw_out[k, i, j, 2] = nan32
                    q_out[k, i, j] = nan32
                else:
                    uvw_out[k, i, j, 0] = u0[k, i, j] * wt0 + u1[k, i, j] * wt1
                    uvw_out[k, i, j, 1] = v0[k, i, j] * wt0 + v1[k, i, j] * wt1
                    uvw_out[k, i, j, 2] = (
                        w0_arr[k, i, j] * wt0 + w1_arr[k, i, j] * wt1
                        if use_w
                        else zero32
                    )
                    q_out[k, i, j] = q0[k, i, j] * wt0 + q1[k, i, j] * wt1


@njit(parallel=True)
def _add_hydrometeors_numba(
    q_out, clwc0, clwc1, ciwc0, ciwc1, sp, levels, wt0, wt1, is_exact, use_sp
):
    """Add exact or linearly interpolated CLWC + CIWC to active q_out in-place."""
    nlev, nlat, nlon = q_out.shape

    for kl in prange(nlev * nlat):
        k = kl // nlat
        i = kl - k * nlat
        lev_k = np.float64(levels[k])

        if is_exact:
            for j in range(nlon):
                if not (use_sp and lev_k > np.float64(sp[i, j])):
                    q_val = q_out[k, i, j] + clwc0[k, i, j]
                    q_out[k, i, j] = q_val + ciwc0[k, i, j]
        else:
            for j in range(nlon):
                if not (use_sp and lev_k > np.float64(sp[i, j])):
                    clwc_val = clwc0[k, i, j] * wt0 + clwc1[k, i, j] * wt1
                    ciwc_val = ciwc0[k, i, j] * wt0 + ciwc1[k, i, j] * wt1
                    q_out[k, i, j] = q_out[k, i, j] + (clwc_val + ciwc_val)


@njit(parallel=True)
def _reorder_planes_numba(src, flip_lat, lon_split):
    """Reorder (n_planes, nlat, nlon) float32 array in parallel (lat flip and/or cyclic lon roll).

    Parameters
    ----------
    src : np.ndarray
        Contiguous 3D float32 array of shape (n_planes, nlat, nlon).
    flip_lat : bool
        If True, reverses latitude axis (S->N to N->S).
    lon_split : int
        Index along longitude where [-180, 180) ordering starts (0 for no roll).

    Returns
    -------
    np.ndarray
        Contiguous reordered float32 array of shape (n_planes, nlat, nlon).
    """
    n_planes, nlat, nlon = src.shape
    out = np.empty((n_planes, nlat, nlon), dtype=np.float32)
    right_len = nlon - lon_split

    for pi in prange(n_planes * nlat):
        p = pi // nlat
        i = pi - p * nlat
        src_i = (nlat - 1 - i) if flip_lat else i

        if lon_split > 0:
            for j in range(right_len):
                out[p, i, j] = src[p, src_i, lon_split + j]
            for j in range(lon_split):
                out[p, i, right_len + j] = src[p, src_i, j]
        else:
            for j in range(nlon):
                out[p, i, j] = src[p, src_i, j]

    return out


# METEO CLASS for atmospheric data handling
# -----------------------------------------
class Meteo:
    """Atmospheric forcing manager loading ERA5 from Google Cloud ARCO or a local Zarr store.

    Handles daily buffering, spatial grid metric calculations,
    linear sub-hourly interpolation, and flux accumulation conventions.

    Parameters
    ----------
    use_surface_pressure : bool, optional
        Whether to load and evaluate 2D surface pressure for terrain masking.
        Default is False (assumes 1000 hPa nominal surface).
    use_spatial_interpolation : bool, optional
        Whether to download surface boundary variables (u10, v10, d2m) needed
        for 3D trilinear spatial wind interpolation and surface-gap humidity.
        Default is True.
    use_hydrometeors : bool, optional
        Whether to download 3D cloud liquid and ice water content (CLWC, CIWC)
        and add them to specific humidity to characterize the vertical moisture profile.
        Default is False.
    era5_source : str, optional
        ERA5 forcing backend: "google_cloud" (ARCO-ERA5 on GCS) or "local_zarr".
        Default is "google_cloud".
    era5_path : str, optional
        Filesystem path to the local ERA5 .zarr store when era5_source="local_zarr".
    use_vertical_velocity : bool, optional
        Whether to load and apply resolved 3D vertical wind velocity (omega, w).
        When False, skips loading ``vertical_velocity`` (~25% less 3D I/O & RAM)
        and enforces ``w = 0.0`` above terrain. Default is True.
    use_temporal_interpolation : bool, optional
        Whether to linearly interpolate instantaneous state variables (u, v, w, q,
        sp, PW, u10, v10, d2m) across sub-hourly steps. When False, holds state
        fields constant at the base hour ``h`` while keeping exact ERA5 hourly
        step-function E/P fluxes. Default is True.
    vertical_levels : int or sequence of int, optional
        Pressure-level configuration: ``25`` (1000..50 hPa, default), ``37``
        (full ERA5 1000..1 hPa), or an explicit list of hPa levels.
    """

    def __init__(
        self,
        use_surface_pressure=False,
        use_spatial_interpolation=True,
        use_hydrometeors=False,
        era5_source="google_cloud",
        era5_path=None,
        use_vertical_velocity=True,
        use_temporal_interpolation=True,
        vertical_levels=25,
    ):
        self.ds_arco = None
        self.use_sp = use_surface_pressure
        self.use_spatial_interp = use_spatial_interpolation
        self.use_hydro = use_hydrometeors
        self.use_w = bool(use_vertical_velocity)
        self.use_temporal_interp = bool(use_temporal_interpolation)
        self.era5_source = str(era5_source).strip().lower()
        if self.era5_source not in ("google_cloud", "local_zarr"):
            raise ValueError(
                f"Unsupported era5_source '{era5_source}'. Expected 'google_cloud' or 'local_zarr'."
            )
        self.era5_path = era5_path

        # 24-hour daily memory buffers
        self.u_buffer, self.v_buffer, self.w_buffer, self.q_buffer = (
            None,
            None,
            None,
            None,
        )
        self.clwc_buffer, self.ciwc_buffer = None, None
        self.E_buffer, self.P_buffer, self.PW_buffer = None, None, None
        self.sp_buffer = None
        self.buffer_date = None
        self._last_prep_state = None
        self._dummy_w_slice = np.zeros((1, 1, 1), dtype=np.float32)
        self.last_buffer_load_s = 0.0
        self.last_meteo_prep_s = 0.0

        self.u10_buffer, self.v10_buffer, self.d2m_buffer = None, None, None

        # Active time step interpolated arrays (interleaved uvw/uvw10 for cache locality)
        self.uvw = None
        self.uvw10 = None
        self.q = None
        self.E, self.P, self.PW = None, None, None
        self.sp = None
        self.q2 = None

        # Grid coordinate definitions
        self.levels, self.lats, self.lons = None, None, None
        self.dlat_m, self.dlon_m, self.surface_areas, self.dp = None, None, None, None

        self.lat0, self.dlat_deg = None, None
        self.lon0, self.dlon_deg = None, None
        self.nlat, self.nlon = None, None

        # Cached coordinate-normalization metadata (computed once in initialize())
        self._flip_lat = False
        self._lon_split = 0
        self._lon_perm = None
        self._target_lats = None
        self._target_lons = None

        self.pressure_levels_to_load = resolve_vertical_levels(vertical_levels)

    def initialize(self):
        """Establish lazy connection to the configured ERA5 Zarr store (Google Cloud ARCO or local)."""
        if self.era5_source == "google_cloud":
            print("Initializing connection to ARCO ERA5 (Google Cloud)...")
            try:
                self.ds_arco = xr.open_zarr(
                    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
                    chunks={"time": 1},
                    storage_options=dict(token="anon"),
                )
                print("   -> Connection established successfully.")
            except Exception as e:
                print(f"FATAL: Failed to connect to ARCO-ERA5: {e}")
                print("Verify network connectivity and ensure 'gcsfs' is installed.")
                raise e
        elif self.era5_source == "local_zarr":
            if not self.era5_path:
                raise ValueError(
                    "era5.path must be provided in the YAML configuration when era5.source is 'local_zarr'."
                )
            print(f"Initializing connection to local ERA5 Zarr store: {self.era5_path}")
            try:
                # Preserve the store's native Zarr chunking without forcing artificial rechunking
                self.ds_arco = xr.open_zarr(self.era5_path)
                print("   -> Local Zarr store opened successfully.")
            except Exception as e:
                print(f"FATAL: Failed to open local ERA5 Zarr store '{self.era5_path}': {e}")
                raise e
        else:
            raise ValueError(
                f"Unsupported era5_source '{self.era5_source}'. Expected 'google_cloud' or 'local_zarr'."
            )

        self._inspect_dataset_coords()

    def _inspect_dataset_coords(self):
        """Cache latitude/longitude reordering plan once from dataset metadata.

        Avoids triggering expensive per-variable Dask `.sortby("longitude")` chunk
        splits during every daily buffer load.
        """
        raw_lons = np.asarray(self.ds_arco.longitude.values)
        raw_lats = np.asarray(self.ds_arco.latitude.values)

        if raw_lons.max() > 180:
            shifted_lons = ((raw_lons + 180) % 360) - 180
        else:
            shifted_lons = raw_lons

        if np.all(np.diff(shifted_lons) >= 0):
            self._lon_split = 0
            self._lon_perm = None
            self._target_lons = shifted_lons.copy()
        else:
            lon_order = np.argsort(shifted_lons, kind="mergesort")
            target_lons = shifted_lons[lon_order]
            split = int(lon_order[0])
            if np.array_equal(
                np.concatenate((shifted_lons[split:], shifted_lons[:split])),
                target_lons,
            ):
                self._lon_split = split
                self._lon_perm = None
            else:
                self._lon_split = 0
                self._lon_perm = lon_order.astype(np.int64)
            self._target_lons = target_lons.copy()

        if raw_lats[0] < raw_lats[-1]:
            self._flip_lat = True
            self._target_lats = raw_lats[::-1].copy()
        else:
            self._flip_lat = False
            self._target_lats = raw_lats.copy()

        # Fail fast if requested pressure levels or optional 3D variables are absent from dataset
        if "level" in self.ds_arco.coords:
            avail_levels = {
                int(round(float(x))) for x in np.asarray(self.ds_arco["level"].values)
            }
            missing_levels = [
                lvl for lvl in self.pressure_levels_to_load if int(lvl) not in avail_levels
            ]
            if missing_levels:
                raise ValueError(
                    f"Requested {len(self.pressure_levels_to_load)} vertical levels "
                    f"({self.pressure_levels_to_load[0]}..{self.pressure_levels_to_load[-1]} hPa), "
                    f"but ERA5 source '{self.era5_source}' is missing {len(missing_levels)} level(s): "
                    f"{missing_levels}. Available levels ({len(avail_levels)}): "
                    f"{sorted(avail_levels, reverse=True)}. "
                    "Use era5.source='google_cloud' (ARCO-ERA5) or a 37-level local Zarr store."
                )

        if self.use_hydro:
            missing_hydro = [
                v
                for v in (
                    "specific_cloud_liquid_water_content",
                    "specific_cloud_ice_water_content",
                )
                if v not in self.ds_arco.data_vars
            ]
            if missing_hydro:
                raise ValueError(
                    f"physics.hydrometeors=True requires {missing_hydro}, which are absent from "
                    f"ERA5 source '{self.era5_source}'. Use era5.source='google_cloud' (ARCO-ERA5) "
                    "or add CLWC/CIWC to the local Zarr store."
                )

        if self.use_w and "vertical_velocity" not in self.ds_arco.data_vars:
            raise ValueError(
                f"physics.use_vertical_velocity=True requires 'vertical_velocity', which is absent "
                f"from ERA5 source '{self.era5_source}'."
            )

    def _clear_daily_buffers(self):
        """Release previous day's buffers before allocating the next day to cap peak RAM."""
        self.q_buffer = None
        self.u_buffer = None
        self.v_buffer = None
        self.w_buffer = None
        self.clwc_buffer = None
        self.ciwc_buffer = None
        self.E_buffer = None
        self.P_buffer = None
        self.PW_buffer = None
        self.sp_buffer = None
        self.u10_buffer = None
        self.v10_buffer = None
        self.d2m_buffer = None

    def _normalize_buffer(self, raw_arr):
        """Return a contiguous float32 array aligned to (..., N->S lat, [-180, 180) lon)."""
        if not self._flip_lat and self._lon_split == 0 and self._lon_perm is None:
            return np.ascontiguousarray(raw_arr, dtype=np.float32)

        if self._lon_perm is None:
            arr = np.ascontiguousarray(raw_arr, dtype=np.float32)
            orig_shape = arr.shape
            nlat, nlon = orig_shape[-2], orig_shape[-1]
            reordered = _reorder_planes_numba(
                arr.reshape(-1, nlat, nlon), self._flip_lat, self._lon_split
            )
            return reordered.reshape(orig_shape)

        arr = raw_arr[..., ::-1, :] if self._flip_lat else raw_arr
        arr = arr[..., self._lon_perm]
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _load_daily_buffer(self, date):
        """Load a 25-slice (00:00..24:00) meteorological block into memory.

        Slices the daily dataset once, releases the previous day's buffers to cap
        peak RAM, batches 2D and 3D Dask `.compute()` calls, and applies fast
        in-memory grid reordering without Dask `.sortby()` chunk splitting.

        Parameters
        ----------
        date : datetime
            Day to load.
        """
        print(f"--- Loading 24-hour meteorological buffer for {date.date()} ---")
        if self._target_lats is None:
            self._inspect_dataset_coords()
        start = datetime(date.year, date.month, date.day, 0, 0)
        end = start + timedelta(hours=24)

        ds_day = self.ds_arco.sel(time=slice(start, end))
        n_time = ds_day.sizes.get("time", 0)
        if n_time < 25:
            raise ValueError(
                f"Expected 25 hourly slices ({start} to {end}) for daily buffer, "
                f"got {n_time} from ERA5 source '{self.era5_source}'."
            )

        # Free previous day's buffers before allocating the new day (~11 GB)
        self._clear_daily_buffers()
        self._last_prep_state = None

        # Bound Dask's local thread pool to the job's CPU allocation (<=32)
        # without altering Numba/OpenMP threading or global Dask settings.
        dask_workers = _resolve_dask_num_workers()

        # 1. Batch-load all required 2D surface variables in one compute() call
        vars_2d = ["evaporation", "total_precipitation", "total_column_water"]
        if self.use_spatial_interp:
            vars_2d.extend(
                [
                    "10m_u_component_of_wind",
                    "10m_v_component_of_wind",
                    "2m_dewpoint_temperature",
                ]
            )
        if self.use_sp:
            print("    -> Downloading Surface Pressure...")
            vars_2d.append("surface_pressure")

        ds_2d = (
            ds_day[vars_2d]
            .transpose("time", "latitude", "longitude")
            .compute(num_workers=dask_workers)
        )
        raw_2d = {v: ds_2d[v].values for v in vars_2d}
        del ds_2d

        self.E_buffer = self._normalize_buffer(raw_2d.pop("evaporation"))
        self.P_buffer = self._normalize_buffer(raw_2d.pop("total_precipitation"))
        self.PW_buffer = self._normalize_buffer(raw_2d.pop("total_column_water"))
        if self.use_spatial_interp:
            self.u10_buffer = self._normalize_buffer(
                raw_2d.pop("10m_u_component_of_wind")
            )
            self.v10_buffer = self._normalize_buffer(
                raw_2d.pop("10m_v_component_of_wind")
            )
            self.d2m_buffer = self._normalize_buffer(
                raw_2d.pop("2m_dewpoint_temperature")
            )
        if self.use_sp:
            self.sp_buffer = self._normalize_buffer(raw_2d.pop("surface_pressure"))

        # 2. Batch-load all required 3D pressure-level variables in one compute() call
        vars_3d = [
            "specific_humidity",
            "u_component_of_wind",
            "v_component_of_wind",
        ]
        if self.use_w:
            vars_3d.append("vertical_velocity")
        if self.use_hydro:
            print("    -> Downloading Hydrometeors (Cloud Liquid & Ice Water Content)...")
            vars_3d.extend(
                [
                    "specific_cloud_liquid_water_content",
                    "specific_cloud_ice_water_content",
                ]
            )

        ds_3d_lazy = (
            ds_day[vars_3d]
            .sel(level=self.pressure_levels_to_load)
            .transpose("time", "level", "latitude", "longitude")
        )
        levels_vals = ds_3d_lazy.level.values
        ds_3d = ds_3d_lazy.compute(num_workers=dask_workers)
        raw_3d = {v: ds_3d[v].values for v in vars_3d}
        del ds_3d

        # Normalize and pop one 3D variable at a time so at most one temporary copy exists
        self.q_buffer = self._normalize_buffer(raw_3d.pop("specific_humidity"))
        self.u_buffer = self._normalize_buffer(raw_3d.pop("u_component_of_wind"))
        self.v_buffer = self._normalize_buffer(raw_3d.pop("v_component_of_wind"))
        if self.use_w:
            self.w_buffer = self._normalize_buffer(raw_3d.pop("vertical_velocity"))
        else:
            self.w_buffer = None
        if self.use_hydro:
            self.clwc_buffer = self._normalize_buffer(
                raw_3d.pop("specific_cloud_liquid_water_content")
            )
            self.ciwc_buffer = self._normalize_buffer(
                raw_3d.pop("specific_cloud_ice_water_content")
            )

        if self.lats is None:
            self.lats = self._target_lats
            self.lons = self._target_lons
            self.levels = levels_vals
            self.compute_grid_info()

        self.buffer_date = date.date()

    @property
    def u(self):
        """Zero-copy view of active 3D zonal wind component u (nlev, nlat, nlon)."""
        return None if self.uvw is None else self.uvw[:, :, :, 0]

    @property
    def v(self):
        """Zero-copy view of active 3D meridional wind component v (nlev, nlat, nlon)."""
        return None if self.uvw is None else self.uvw[:, :, :, 1]

    @property
    def w(self):
        """Zero-copy view of active 3D vertical velocity component w (nlev, nlat, nlon)."""
        return None if self.uvw is None else self.uvw[:, :, :, 2]

    @property
    def u10(self):
        """Zero-copy view of active 10 m zonal wind component u10 (nlat, nlon)."""
        return None if self.uvw10 is None else self.uvw10[:, :, 0]

    @property
    def v10(self):
        """Zero-copy view of active 10 m meridional wind component v10 (nlat, nlon)."""
        return None if self.uvw10 is None else self.uvw10[:, :, 1]

    @property
    def w10(self):
        """Zero-copy view of active 10 m vertical velocity component w10 (nlat, nlon)."""
        return None if self.uvw10 is None else self.uvw10[:, :, 2]

    def _allocate_active_arrays(self):
        """Pre-allocate active 3D and 2D meteorological work arrays once per grid."""
        nlev = len(self.levels)
        self.uvw = np.empty((nlev, self.nlat, self.nlon, 3), dtype=np.float32)
        self.q = np.empty((nlev, self.nlat, self.nlon), dtype=np.float32)

        if self.use_sp:
            self.sp = np.empty((self.nlat, self.nlon), dtype=np.float32)
        else:
            self.sp = np.full((self.nlat, self.nlon), 1000.0, dtype=np.float32)

        self.PW = np.empty((self.nlat, self.nlon), dtype=np.float32)
        self.E = np.empty((self.nlat, self.nlon), dtype=np.float32)
        self.P = np.empty((self.nlat, self.nlon), dtype=np.float32)

        if self.use_spatial_interp:
            # Zero-initialized so component 2 (w10) remains 0.0 across all time steps
            self.uvw10 = np.zeros((self.nlat, self.nlon, 3), dtype=np.float32)
            self.q2 = np.empty((self.nlat, self.nlon), dtype=np.float32)
        else:
            self.uvw10 = np.zeros((1, 1, 3), dtype=np.float32)
            self.q2 = np.zeros((self.nlat, self.nlon), dtype=np.float32)

    def _set_active_hour(self, h, m_frac, forward=True):
        """Interpolate variables between consecutive hours in-place using Numba kernels.

        Parameters
        ----------
        h : int
            Hour index (0 to 23; or 24 when m_frac == 0.0 for backward 00:00 reads).
        m_frac : float
            Fractional hour [0.0 to 1.0].
        forward : bool, optional
            Tracking direction (governs flux accumulation alignment).
        """
        if self.uvw is None:
            self._allocate_active_arrays()

        is_on_hour = m_frac == 0.0

        # Align with ERA5 hourly accumulation convention (must use is_on_hour before temporal toggle)
        if forward:
            flux_idx = h + 1
        else:
            flux_idx = h if is_on_hour else h + 1

        is_exact = is_on_hour or (not self.use_temporal_interp)
        if not self.use_temporal_interp:
            prep_state = (self.buffer_date, h, flux_idx)
            if prep_state == self._last_prep_state:
                return
            self._last_prep_state = prep_state
        else:
            self._last_prep_state = None

        h1 = h if is_exact else h + 1
        wt0 = np.float32(1.0) if is_exact else np.float32(1.0 - m_frac)
        wt1 = np.float32(0.0) if is_exact else np.float32(m_frac)

        sp0 = self.sp_buffer[h] if self.use_sp else self.sp
        sp1 = self.sp_buffer[h1] if self.use_sp else self.sp

        _prep_2d_core_numba(
            self.sp,
            self.PW,
            self.E,
            self.P,
            sp0,
            sp1,
            self.PW_buffer[h],
            self.PW_buffer[h1],
            self.E_buffer[flux_idx],
            self.P_buffer[flux_idx],
            wt0,
            wt1,
            is_exact,
            self.use_sp,
        )

        if self.use_spatial_interp:
            _prep_2d_surface_interp_numba(
                self.uvw10,
                self.q2,
                self.u10_buffer[h],
                self.u10_buffer[h1],
                self.v10_buffer[h],
                self.v10_buffer[h1],
                self.d2m_buffer[h],
                self.d2m_buffer[h1],
                self.sp,
                wt0,
                wt1,
                is_exact,
            )

        w0_slice = self.w_buffer[h] if self.use_w else self._dummy_w_slice
        w1_slice = self.w_buffer[h1] if self.use_w else self._dummy_w_slice

        _prep_3d_fields_numba(
            self.uvw,
            self.q,
            self.u_buffer[h],
            self.u_buffer[h1],
            self.v_buffer[h],
            self.v_buffer[h1],
            w0_slice,
            w1_slice,
            self.q_buffer[h],
            self.q_buffer[h1],
            self.sp,
            self.levels,
            wt0,
            wt1,
            is_exact,
            self.use_sp,
            self.use_w,
        )

        if self.use_hydro:
            _add_hydrometeors_numba(
                self.q,
                self.clwc_buffer[h],
                self.clwc_buffer[h1],
                self.ciwc_buffer[h],
                self.ciwc_buffer[h1],
                self.sp,
                self.levels,
                wt0,
                wt1,
                is_exact,
                self.use_sp,
            )

    def load_data(self, date, forward=True):
        """Load meteorological fields for the requested timestamp.
        Automatically triggers buffer updates across day boundaries.

        In backward mode, exact midnight timestamps (00:00) are served from index 24
        of the preceding day's 25-slice buffer (00:00..24:00) so the first backward
        step of a month (e.g., June 1 00:00) does not download an extra day.
        """
        if not forward and date.hour == 0 and date.minute == 0 and date.second == 0:
            buf_date_arg = date - timedelta(days=1)
            logical_buffer_id = buf_date_arg.date()
            h_idx = 24
            m_frac = 0.0
        else:
            buf_date_arg = date
            logical_buffer_id = date.date()
            h_idx = date.hour
            m_frac = (date.minute * 60.0 + date.second) / 3600.0

        if logical_buffer_id != self.buffer_date:
            t_buf = time.perf_counter()
            self._load_daily_buffer(buf_date_arg)
            self.last_buffer_load_s = time.perf_counter() - t_buf
            self.buffer_date = logical_buffer_id
        else:
            self.last_buffer_load_s = 0.0

        t_prep = time.perf_counter()
        self._set_active_hour(h_idx, m_frac, forward)
        self.last_meteo_prep_s = time.perf_counter() - t_prep

    def compute_grid_info(self):
        """Compute grid metric dimensions, cell surface areas, and layer thicknesses."""
        print("Computing grid metrics and layer thicknesses")

        self.nlat = len(self.lats)
        self.nlon = len(self.lons)
        self.lat0 = float(self.lats[0])
        self.lon0 = float(self.lons[0])
        self.dlat_deg = float(self.lats[1] - self.lats[0])
        self.dlon_deg = float(self.lons[1] - self.lons[0])

        lat_rad = np.radians(self.lats)
        self.dlat_m = (
            111132.92
            - 559.82 * np.cos(2 * lat_rad)
            + 1.175 * np.cos(4 * lat_rad)
            - 0.0023 * np.cos(6 * lat_rad)
        ).astype(np.float32)

        # Evaluate polar rows (±90°) at the midpoint of the half-width polar cap
        # (±(90° - 0.25 * |dlat_deg|), e.g., ±89.9375° -> ~121.8 m/deg) to avoid cos(±90°) ≈ 0 singularity
        eff_lats = self.lats.astype(np.float64, copy=True)
        polar_mask = np.abs(eff_lats) >= 90.0
        if np.any(polar_mask):
            polar_cap_lat = 90.0 - 0.25 * abs(self.dlat_deg)
            eff_lats[polar_mask] = np.sign(eff_lats[polar_mask]) * polar_cap_lat
        eff_lat_rad = np.radians(eff_lats)
        self.dlon_m = (
            111412.84 * np.cos(eff_lat_rad)
            - 93.5 * np.cos(3 * eff_lat_rad)
            + 0.118 * np.cos(5 * eff_lat_rad)
        ).astype(np.float32)

        # Areas
        R = 6371000.0
        lat_b = np.zeros(self.nlat + 1)
        lat_b[1:-1] = 0.5 * (self.lats[:-1] + self.lats[1:])
        lat_b[0] = self.lats[0] - 0.5 * self.dlat_deg
        lat_b[-1] = self.lats[-1] + 0.5 * self.dlat_deg
        lat_b = np.clip(lat_b, -90, 90)
        lon_b = np.zeros(self.nlon + 1)
        lon_b[1:-1] = 0.5 * (self.lons[:-1] + self.lons[1:])
        lon_b[0] = self.lons[0] - 0.5 * self.dlon_deg
        lon_b[-1] = self.lons[-1] + 0.5 * self.dlon_deg

        sin_diff = np.abs(
            np.sin(np.radians(lat_b[1:])) - np.sin(np.radians(lat_b[:-1]))
        )
        lon_diff = np.abs(np.radians(lon_b[1:]) - np.radians(lon_b[:-1]))
        self.surface_areas = (R**2 * sin_diff[:, None] * lon_diff[None, :]).astype(
            np.float32
        )

        # Levels thickness (dp)
        bounds = np.zeros(len(self.levels) + 1)
        bounds[1:-1] = (self.levels[:-1] + self.levels[1:]) / 2.0
        bounds[0] = self.levels[0] + (self.levels[0] - self.levels[1]) / 2.0
        bounds[-1] = self.levels[-1] - (self.levels[-2] - self.levels[-1]) / 2.0

        self.dp = np.abs(bounds[:-1] - bounds[1:]).astype(np.float32)
        self._allocate_active_arrays()

        print("   -> Grid metrics successfully computed.")


    def close(self):
        """Close connection to ERA5 Zarr store."""
        if self.ds_arco:
            self.ds_arco.close()
            print("ERA5 Zarr connection closed.")
