"""UTrack: Lagrangian Atmospheric Moisture Tracking Model (v2.1.0)

This module provides the primary execution pipeline for running global or regional
forward and backward atmospheric moisture tracking simulations using ERA5 atmospheric
forcing.

Copyright (C) 2026 Vittorio Giordano and contributors.
Based on the original UTrack model by Obbe A. Tuinenburg and Arie Staal (2020, HESS).
Licensed under the GNU General Public License v3.0 (see LICENSE for details).

Usage
-----
Run directly from the repository root by supplying a YAML configuration file,
simulation year, month, and optional tracking direction override. Example command:

    python3 src/UTrack_tracking.py --config configs/config_utrack.yml --year 2024 --month 5 --direction fwd

"""

import argparse
import calendar
import os
import random
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from numba import get_num_threads
from UTrack_functions import (
    ERA5_PRESSURE_LEVELS_25,
    Meteo,
    accumulate_deposition,
    accumulate_era5_zonal_moisture,
    aggregate_cell_moisture,
    aggregate_moisture_and_density,
    compute_area_weighted_metrics_numba,
    compute_stat_grid_areas,
    create_parcels_mask_stochastic,
    initialize_atmosphere_tcw_fractional,
    insert_new_parcels_in_place,
    load_regional_mask,
    resolve_start_from_surface,
    resolve_vertical_levels,
    run_advection_step,
    run_budget_step,
    run_global_cleanup_step,
)


# CLI arguments
# ------------------------------
def parse_arguments():
    parser = argparse.ArgumentParser(description="UTrack Lagrangian Model")
    parser.add_argument(
        "--config", type=str, required=True, help=".yml configuration file path"
    )
    parser.add_argument("--year", type=int, required=True, help="Year of simulation")
    parser.add_argument("--month", type=int, required=True, help="Month of simulation")
    parser.add_argument(
        "--direction",
        type=str,
        choices=["fwd", "bwd", "forward", "backward"],
        default=None,
        help="Optional override for tracking.forward_tracking ('fwd'/'forward' or 'bwd'/'backward').",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    YEAR = args.year
    MONTH = args.month

    # Parameters from .yml config file
    # ------------------------------
    print(f"Loading configuration from: {args.config}")
    try:
        with open(args.config, "r") as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        print(f"Error: Configuration file '{args.config}' not found.")
        sys.exit(1)

    # Domain configuration
    global_mask = config["domain"].get("global_mask", False)
    singlepoint = config["domain"]["singlepoint"]
    single_point_coords = config["domain"]["single_point_coords"]
    LSM_FILE = config["domain"]["mask_file"]

    # Tracking parameters
    forward_tracking = config["tracking"]["forward_tracking"]
    if args.direction is not None:
        forward_tracking = args.direction.lower() in ("fwd", "forward")
        print(
            f"CLI override: forward_tracking = {forward_tracking} (--direction {args.direction})"
        )
    if "validation_mode" in config["tracking"]:
        validation_mode = bool(config["tracking"]["validation_mode"])
    elif "reconstruct_mode" in config["tracking"]:
        validation_mode = bool(config["tracking"]["reconstruct_mode"])
        print(
            "WARNING: 'reconstruct_mode' is deprecated; please rename it to 'validation_mode' in your YAML config."
        )
    else:
        validation_mode = False
    DOMAIN_FILLING = bool(config["tracking"].get("domain_filling", False))
    if DOMAIN_FILLING and not validation_mode:
        raise ValueError(
            "Invalid configuration: 'domain_filling: true' is only allowed when 'validation_mode: true'."
        )
    tracking_duration_days = config["tracking"]["tracking_duration_days"]

    # Physics parameters
    START_FROM_SURFACE, _sfs_desc = resolve_start_from_surface(
        config["physics"].get("start_from_surface", "auto"), forward_tracking
    )
    USE_SURFACE_PRESSURE = config["physics"]["use_surface_pressure"]
    USE_MIXING = config["physics"]["use_mixing"]
    MIXING_TIMESCALE = float(config["physics"]["mixing_timescale"])
    USE_VERTICAL_VELOCITY = bool(config["physics"].get("use_vertical_velocity", True))
    VERTICAL_LEVELS_CFG = config["physics"].get("vertical_levels", 25)
    VERTICAL_LEVELS_LIST = resolve_vertical_levels(VERTICAL_LEVELS_CFG)
    if "hydrometeors" in config["physics"]:
        USE_HYDROMETEORS = bool(config["physics"]["hydrometeors"])
    elif "use_hydrometeors" in config["physics"]:
        USE_HYDROMETEORS = bool(config["physics"]["use_hydrometeors"])
        print(
            "WARNING: 'use_hydrometeors' is deprecated; please rename it to 'hydrometeors' in your YAML config."
        )
    else:
        USE_HYDROMETEORS = False

    # Numerical settings
    parcels_per_mm = config["numerics"]["parcels_per_mm"]
    dt_hours = float(config["numerics"]["dt_hours"])
    MAX_PARCELS = config["numerics"]["max_parcels"]
    USE_SPATIAL_INTERPOLATION = bool(
        config["numerics"].get("use_spatial_interpolation", True)
    )
    USE_TEMPORAL_INTERPOLATION = bool(
        config["numerics"].get("use_temporal_interpolation", True)
    )

    # System outputs
    output_dir = config["system"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    ENABLE_PROFILING = bool(config["system"].get("enable_profiling", False))
    SAVE_PARCEL_DENSITY = bool(config["system"].get("save_parcel_density", False))
    SAVE_HOURLY_METRICS = bool(config["system"].get("save_hourly_metrics", False))
    if SAVE_HOURLY_METRICS and not validation_mode:
        print(
            "WARNING: save_hourly_metrics requires validation_mode=True. Disabling save_hourly_metrics."
        )
        SAVE_HOURLY_METRICS = False
    SAVE_TRAJECTORIES = bool(config["system"].get("save_trajectories", False))
    if SAVE_TRAJECTORIES and not singlepoint:
        print(
            "WARNING: save_trajectories requires singlepoint=True. Disabling save_trajectories."
        )
        SAVE_TRAJECTORIES = False

    # ERA5 forcing source
    era5_cfg = config.get("era5", {}) or {}
    ERA5_SOURCE = str(era5_cfg.get("source", "google_cloud")).strip().lower()
    ERA5_PATH = era5_cfg.get("path", None)

    sim_wall_start = time.perf_counter()

    # Parcels array columns (14 columns)
    cols = [
        "lat",
        "lon",
        "lev",
        "mst",
        "orig_mst",
        "time",
        "start_time",
        "slat",
        "slon",
        "clat",
        "clon",
        "status",
        "id",
        "allocated",
    ]

    # temporal setup
    dt = timedelta(hours=dt_hours)
    dt_sec = dt.total_seconds()

    _, last_day = calendar.monthrange(YEAR, MONTH)
    month_start = datetime(YEAR, MONTH, 1, 0, 0)
    month_last_hour = datetime(YEAR, MONTH, last_day, 23, 0)
    month_next_start = month_last_hour + timedelta(hours=1)
    # Exact symmetric 1-month window [month_start, month_next_start):
    # - Forward: releases 00:00..23:00 (last_day), advects & identifies 00:00..23:45 (for dt=0.25 h).
    # - Backward: releases next-month 00:00..day-1 01:00, advects & identifies next-month 00:00..day-1 00:15.
    if forward_tracking:
        target_start = month_start
        target_end = month_next_start - dt
        month_release_limit = month_last_hour
    else:
        target_start = month_start + dt
        target_end = month_next_start
        month_release_limit = month_start + timedelta(hours=1)

    if validation_mode:
        if DOMAIN_FILLING:
            print(
                f"Validation Mode enabled (Domain-Filling TCW initialization; skipping initialization period): "
                f"targeting {month_start.strftime('%Y-%m')}"
            )
        else:
            initialization_days = tracking_duration_days
            print(
                f"Validation Mode enabled ({initialization_days}-day initialization): targeting {month_start.strftime('%Y-%m')}"
            )
        if not global_mask:
            print(
                "WARNING: Validation mode is designed for global_mask=True; "
                "regional or single-point runs are not mass-closed against bulk ERA5 reference fields."
            )

        if forward_tracking:
            curr_date = (
                target_start
                if DOMAIN_FILLING
                else target_start - timedelta(days=initialization_days)
            )
            simulation_end_date = target_end  # Stop at final sub-step of target month (e.g., 23:45)
            release_limit_date = (
                month_release_limit  # Stop parcel release at 23:00 of the last day
            )
            time_step = dt  # Positive

        else:
            curr_date = (
                target_end
                if DOMAIN_FILLING
                else target_end + timedelta(days=initialization_days)
            )
            simulation_end_date = (
                target_start  # Stop at final backward sub-step of target month (e.g., day 1 00:15)
            )
            release_limit_date = (
                month_release_limit  # Stop parcel release at day 1 01:00
            )
            time_step = -dt  # Negative

    else:
        # Standard tracking mode
        print("Standard Tracking Mode (no initialization)")

        if forward_tracking:
            time_step = dt
            curr_date = target_start
            release_limit_date = month_release_limit
            simulation_end_date = target_end + timedelta(
                days=tracking_duration_days
            )
        else:
            time_step = -dt
            curr_date = target_end
            release_limit_date = month_release_limit
            simulation_end_date = target_start - timedelta(
                days=tracking_duration_days
            )

    print(f"Simulation Start:               {curr_date}")
    print(f"Simulation End:                 {simulation_end_date}")
    if validation_mode:
        print(f"Validation Window:              {target_start} <-> {target_end}")
    else:
        print(f"Release Window:                 {target_start} <-> {target_end}")
        print(
            f"Moisture Identification Window: {curr_date} <-> {simulation_end_date}"
        )
    print(
        f"Start From Surface:             {START_FROM_SURFACE} ({_sfs_desc})"
    )
    print(
        f"Vertical Velocity (w):          {'Enabled' if USE_VERTICAL_VELOCITY else 'Disabled (w = 0)'}"
    )
    print(
        f"Vertical Levels:                {len(VERTICAL_LEVELS_LIST)} ({VERTICAL_LEVELS_LIST[0]}..{VERTICAL_LEVELS_LIST[-1]} hPa)"
    )
    print(
        f"Vertical Mixing:                "
        + (f"Enabled (tau = {MIXING_TIMESCALE:g} s)" if USE_MIXING else "Disabled")
    )
    print(
        f"Spatial Interpolation:          {'3D Trilinear' if USE_SPATIAL_INTERPOLATION else 'Nearest-Neighbor'} "
        f"(Temporal: {'Linear' if USE_TEMPORAL_INTERPOLATION else 'None / Hourly Step'})"
    )
    print(
        f"Hydrometeors:                   {'Enabled (q + CLWC + CIWC)' if USE_HYDROMETEORS else 'Disabled (vapor only)'}"
    )
    print(
        f"ERA5 Source:                    {ERA5_SOURCE}"
        + (f" ({ERA5_PATH})" if ERA5_SOURCE == "local_zarr" else "")
    )
    print(
        f"Parcel Density Diagnostics:     {'Enabled (2D + zonal level x lat)' if SAVE_PARCEL_DENSITY else 'Disabled'}"
    )
    print(
        f"Hourly Metrics Engine:          {'Enabled (TCW + inst/hourly flux CSV & NC)' if SAVE_HOURLY_METRICS else 'Disabled'}"
    )
    print(
        f"Trajectory Export:              {'Enabled (Parquet)' if SAVE_TRAJECTORIES else 'Disabled'}"
    )
    sim_start_date = curr_date
    ref_timestamp = sim_start_date.timestamp()

    # Initialize Meteorological Data Manager
    # ------------------------------
    t_setup_start = time.perf_counter() if ENABLE_PROFILING else 0.0
    m = Meteo(
        use_surface_pressure=USE_SURFACE_PRESSURE,
        use_spatial_interpolation=USE_SPATIAL_INTERPOLATION,
        use_hydrometeors=USE_HYDROMETEORS,
        era5_source=ERA5_SOURCE,
        era5_path=ERA5_PATH,
        use_vertical_velocity=USE_VERTICAL_VELOCITY,
        use_temporal_interpolation=USE_TEMPORAL_INTERPOLATION,
        vertical_levels=VERTICAL_LEVELS_LIST,
    )
    m.initialize()
    m.load_data(curr_date, forward_tracking)
    init_buf_load_s = m.last_buffer_load_s
    init_meteo_prep_s = m.last_meteo_prep_s

    output_map = np.zeros((len(m.lats), len(m.lons)), dtype=np.float64)
    n_accum_chunks = max(1, min(int(get_num_threads()), 32))
    thread_maps = np.empty(
        (n_accum_chunks, len(m.lats), len(m.lons)), dtype=np.float64
    )

    print(f"Pre-allocating memory for {MAX_PARCELS} parcels (Object Pool)...")
    parcels = np.zeros((MAX_PARCELS, len(cols)), dtype=np.float32)

    # Validation-only reference arrays and snapshot scheduling
    # ------------------------------
    if validation_mode:
        reference_map_output = np.zeros((len(m.lats), len(m.lons)), dtype=np.float64)
        reference_map_input = np.zeros((len(m.lats), len(m.lons)), dtype=np.float64)

        tot_lagrangian_tcw = np.zeros((len(m.lats), len(m.lons)), dtype=np.float64)
        tot_era5_tcw = np.zeros((len(m.lats), len(m.lons)), dtype=np.float64)

        num_snapshots = 5
        boundary_date = target_start if forward_tracking else target_end

        snap_start_hour = month_start if forward_tracking else (month_start + timedelta(hours=1))
        total_hours = int((month_last_hour - month_start).total_seconds() / 3600.0)
        all_possible_dates = [
            snap_start_hour + timedelta(hours=i) for i in range(total_hours + 1)
        ]

        if boundary_date in all_possible_dates:
            all_possible_dates.remove(boundary_date)

        random_dates = random.sample(all_possible_dates, num_snapshots - 1)
        if forward_tracking:
            snapshot_dates = [boundary_date] + sorted(random_dates)
        else:
            snapshot_dates = [boundary_date] + sorted(random_dates, reverse=True)

        print(f"Snapshots: {[d.strftime('%Y-%m-%d %H:%M') for d in snapshot_dates]}")

        snap_lag_tcw = np.zeros(
            (num_snapshots, len(m.lats), len(m.lons)), dtype=np.float64
        )
        snap_era5_tcw = np.zeros(
            (num_snapshots, len(m.lats), len(m.lons)), dtype=np.float64
        )
        snap_era5_flux = np.zeros(
            (num_snapshots, len(m.lats), len(m.lons)), dtype=np.float64
        )
        snap_lag_flux = np.zeros(
            (num_snapshots, len(m.lats), len(m.lons)), dtype=np.float64
        )

    # Optional parcel density diagnostics (2D spatial + zonal level x lat)
    n_density_samples = 0
    if SAVE_PARCEL_DENSITY:
        nlev_dens = len(m.levels)
        tot_parcel_count_2d = np.zeros((m.nlat, m.nlon), dtype=np.float64)
        tot_parcel_count_zonal = np.zeros((nlev_dens, m.nlat), dtype=np.float64)
        tot_parcel_moisture_zonal = np.zeros((nlev_dens, m.nlat), dtype=np.float64)
        tot_era5_moisture_zonal = np.zeros((nlev_dens, m.nlat), dtype=np.float64)
        thread_count_2d = np.empty((n_accum_chunks, m.nlat, m.nlon), dtype=np.int32)
        thread_count_zonal = np.empty((n_accum_chunks, nlev_dens, m.nlat), dtype=np.int64)
        thread_mst_zonal = np.empty((n_accum_chunks, nlev_dens, m.nlat), dtype=np.float64)

    # Optional online hourly metrics engine (all validation hours -> CSV + 1D NetCDF)
    hourly_metrics_records = []
    hourly_substep_count = 0
    steps_per_hour = max(1, int(round(1.0 / dt_hours)))
    if SAVE_HOURLY_METRICS:
        stat_area_m2 = compute_stat_grid_areas(m.lats, m.lons)
        hourly_output_map = np.zeros((m.nlat, m.nlon), dtype=np.float64)
        hourly_era5_flux = np.zeros((m.nlat, m.nlon), dtype=np.float64)

    particle_id_counter = 0 if SAVE_TRAJECTORIES else None
    parcels_history_list = []

    dir_str = "fwd" if forward_tracking else "bwd"

    # Directory for trajectories (only created when trajectory export is enabled)
    if SAVE_TRAJECTORIES:
        traj_dir = os.path.join(
            output_dir, "trajectories", f"{YEAR}_{MONTH:02d}_{dir_str}_SP"
        )
        os.makedirs(traj_dir, exist_ok=True)

    # Release domain definition
    # ------------------------------
    print("Defining release domain")
    if singlepoint:
        print(f"MODE: Single Point Release at {single_point_coords}")
        mask_array = np.zeros((len(m.lats), len(m.lons)), dtype=np.float32)
        lat_idx = (np.abs(m.lats - single_point_coords[0])).argmin()
        lon_idx = (np.abs(m.lons - single_point_coords[1])).argmin()
        mask_array[lat_idx, lon_idx] = 1.0
        print(f"  -> grid indexes: [{lat_idx}, {lon_idx}]")

    elif global_mask:
        print("MODE: Global Release domain")
        mask_array = np.ones((len(m.lats), len(m.lons)), dtype=np.float32)
        print(f"  -> Global Mask active: {m.nlat * m.nlon} source cells.")

    else:
        print(f"MODE: Custom Regional Mask from {LSM_FILE}")
        mask_array = load_regional_mask(
            LSM_FILE, m.lats, m.lons, check_resolution=False
        )
        num_active_cells = int(np.sum(mask_array))
        print(f"  -> Regional Mask active: {num_active_cells} source cells found.")

    # Domain-Filling Instantaneous Initialization (Validation Mode only)
    # ------------------------------
    num_active = 0
    if validation_mode and DOMAIN_FILLING:
        print("Initializing atmosphere via Domain-Filling (ERA5 Total Column Water)...")
        t_df_start = time.perf_counter()
        sp_coords_pass = single_point_coords if singlepoint else None
        initial_parcels = initialize_atmosphere_tcw_fractional(
            mask_array,
            curr_date,
            m,
            parcels_per_mm,
            cols,
            current_id_counter=particle_id_counter,
            single_point_coords=sp_coords_pass,
            ref_timestamp=ref_timestamp,
        )
        num_initial = len(initial_parcels)
        if num_initial > MAX_PARCELS:
            raise MemoryError(
                f"MAX_PARCELS ({MAX_PARCELS}) is too small for {num_initial} initial Domain-Filling TCW parcels."
            )
        elif num_initial > 0:
            parcels[:num_initial, :] = initial_parcels
            num_active = num_initial
            if SAVE_TRAJECTORIES:
                particle_id_counter += num_initial
            print(
                f"  -> {num_initial} TCW parcels generated and loaded in {time.perf_counter() - t_df_start:.2f}s."
            )
        else:
            print("  -> Domain-Filling warning: zero TCW moisture in release domain.")

    # Main Simulation Loop
    # ------------------------------
    total_released = 0.0
    is_first_accum_step = True

    # Profiling Timers (active only when ENABLE_PROFILING is True)
    if ENABLE_PROFILING:
        setup_time_s = max(
            0.0,
            (time.perf_counter() - t_setup_start)
            - (init_buf_load_s + init_meteo_prep_s),
        )
        # Seed Day-1 buffer load & prep into the first hourly record so column totals are exact
        time_acc_buf_load = init_buf_load_s
        time_acc_meteo_prep = init_meteo_prep_s
        time_acc_create = 0.0
        time_acc_insert = 0.0
        time_acc_adv = 0.0
        time_acc_agg = 0.0
        time_acc_budg = 0.0
        time_acc_clean = 0.0
        time_acc_hour_total = init_buf_load_s + init_meteo_prep_s
        is_first_profile_row = True
        profiling_records = []

    print("Starting trajectory integration loop...")

    while (forward_tracking and curr_date <= simulation_end_date) or (
        not forward_tracking and curr_date >= simulation_end_date
    ):
        if ENABLE_PROFILING:
            t_iter_start = time.perf_counter()

        m.load_data(curr_date, forward_tracking)
        if ENABLE_PROFILING:
            time_acc_buf_load += m.last_buffer_load_s
            time_acc_meteo_prep += m.last_meteo_prep_s

        if validation_mode:
            do_accumulate = target_start <= curr_date <= target_end
        else:
            do_accumulate = True

        if validation_mode and do_accumulate and is_first_accum_step:
            if num_active > 0:
                valid_parcels_mask = parcels[:, 11] == 1.0
                input_from_init = float(
                    np.sum(parcels[valid_parcels_mask, 3], dtype=np.float64)
                )
                total_released += input_from_init
                init_label = (
                    "Domain-Filling TCW initialization"
                    if DOMAIN_FILLING
                    else "initialization period"
                )
                print(
                    f"  -> Validation Window Start: Added {input_from_init/10**3:.2e} m3 from active parcels from {init_label}."
                )
            is_first_accum_step = False

        if validation_mode and do_accumulate:
            if forward_tracking:
                current_flux = m.P
                input_flux = m.E
            else:
                current_flux = m.E
                input_flux = m.P

            reference_map_output += current_flux * dt_sec * m.surface_areas
            reference_map_input += input_flux * dt_sec * m.surface_areas

        if forward_tracking:
            in_release_window = curr_date <= release_limit_date
        else:
            in_release_window = curr_date >= release_limit_date

        # Hourly parcels release
        if curr_date.minute == 0 and in_release_window:
            if ENABLE_PROFILING:
                t0 = time.perf_counter()

            sp_coords_pass = single_point_coords if singlepoint else None

            new_p = create_parcels_mask_stochastic(
                mask_array,
                curr_date,
                3600.0,
                m,
                parcels_per_mm,
                forward_tracking,
                cols,
                particle_id_counter,
                START_FROM_SURFACE,
                sp_coords_pass,
                ref_timestamp=ref_timestamp,
            )
            if ENABLE_PROFILING:
                time_acc_create += time.perf_counter() - t0

            num_new = len(new_p)
            if num_new > 0:
                if ENABLE_PROFILING:
                    t0 = time.perf_counter()
                success = insert_new_parcels_in_place(parcels, new_p)
                if not success:
                    raise MemoryError(
                        f"Parcel pool exhausted! Preallocated MAX_PARCELS={MAX_PARCELS} "
                        f"is too small for current simulation density."
                    )
                if ENABLE_PROFILING:
                    time_acc_insert += time.perf_counter() - t0

                if do_accumulate:
                    total_released += float(np.sum(new_p[:, 4], dtype=np.float64))

                if SAVE_TRAJECTORIES:
                    particle_id_counter += num_new

                num_active += num_new

        if num_active > 0:
            flux_grid = m.P if forward_tracking else m.E
            pw_safe = np.maximum(m.PW, 1e-6)
            fraction_grid = (flux_grid * dt_sec) / pw_safe
            fraction_grid = np.minimum(fraction_grid, 1.0)

            if ENABLE_PROFILING:
                t0 = time.perf_counter()
            run_advection_step(
                parcels,
                dt_sec,
                m.uvw,
                m.uvw10,
                m.q,
                m.q2,
                m.sp,
                m.levels,
                m.dp,
                m.dlat_m,
                m.dlon_m,
                forward_tracking,
                m.lat0,
                m.dlat_deg,
                m.lon0,
                m.dlon_deg,
                m.nlat,
                m.nlon,
                USE_MIXING,
                MIXING_TIMESCALE,
                USE_SPATIAL_INTERPOLATION,
            )
            if ENABLE_PROFILING:
                time_acc_adv += time.perf_counter() - t0

            if (validation_mode or SAVE_PARCEL_DENSITY) and do_accumulate and curr_date.minute == 0:
                if ENABLE_PROFILING:
                    t0 = time.perf_counter()
                if SAVE_PARCEL_DENSITY:
                    sum_moisture, cnt_2d, cnt_zon, mst_zon = aggregate_moisture_and_density(
                        parcels,
                        m.lat0,
                        m.dlat_deg,
                        m.lon0,
                        m.dlon_deg,
                        m.nlat,
                        m.nlon,
                        m.levels,
                        thread_maps,
                        thread_count_2d,
                        thread_count_zonal,
                        thread_mst_zonal,
                    )
                    tot_parcel_count_2d += cnt_2d
                    tot_parcel_count_zonal += cnt_zon
                    tot_parcel_moisture_zonal += mst_zon
                    tot_era5_moisture_zonal += accumulate_era5_zonal_moisture(
                        m.q, m.dp, m.sp, m.levels, m.surface_areas
                    )
                    n_density_samples += 1
                else:
                    sum_moisture = aggregate_cell_moisture(
                        parcels,
                        m.lat0,
                        m.dlat_deg,
                        m.lon0,
                        m.dlon_deg,
                        m.nlat,
                        m.nlon,
                        thread_maps,
                    )
                if ENABLE_PROFILING:
                    time_acc_agg += time.perf_counter() - t0

                if validation_mode:
                    era5_tcw_grid = m.PW * m.surface_areas
                    tot_lagrangian_tcw += sum_moisture
                    tot_era5_tcw += era5_tcw_grid

                    need_inst_flux = SAVE_HOURLY_METRICS or (curr_date in snapshot_dates)
                    if need_inst_flux:
                        grid_volumes_requested = flux_grid * dt_sec * m.surface_areas
                        step_deposited = sum_moisture * fraction_grid

                    if curr_date in snapshot_dates:
                        idx = snapshot_dates.index(curr_date)
                        snap_lag_tcw[idx, :, :] = sum_moisture
                        snap_era5_tcw[idx, :, :] = era5_tcw_grid
                        snap_era5_flux[idx, :, :] = grid_volumes_requested
                        snap_lag_flux[idx, :, :] = step_deposited
                        print(
                            f"  -> [DIAGN] Snapshot {idx + 1}/{num_snapshots} taken: {curr_date}"
                        )

                    if SAVE_HOURLY_METRICS:
                        tr, trmse, tmae, tkge, tvu, tve, tdv = (
                            compute_area_weighted_metrics_numba(
                                sum_moisture, era5_tcw_grid, stat_area_m2
                            )
                        )
                        fr, frmse, fmae, fkge, fvu, fve, fdv = (
                            compute_area_weighted_metrics_numba(
                                step_deposited, grid_volumes_requested, stat_area_m2
                            )
                        )
                        hourly_metrics_records.append(
                            {
                                "Date": curr_date,
                                "Active_Parcels": int(num_active),
                                "tcw_r": tr,
                                "tcw_RMSE": trmse,
                                "tcw_MAE": tmae,
                                "tcw_KGE": tkge,
                                "tcw_vol_utrack_km3": tvu,
                                "tcw_vol_era5_km3": tve,
                                "tcw_dV_pct": tdv,
                                "flux_inst_r": fr,
                                "flux_inst_RMSE": frmse,
                                "flux_inst_MAE": fmae,
                                "flux_inst_KGE": fkge,
                                "flux_inst_vol_utrack_km3": fvu,
                                "flux_inst_vol_era5_km3": fve,
                                "flux_inst_dV_pct": fdv,
                                "flux_hourly_r": np.nan,
                                "flux_hourly_RMSE": np.nan,
                                "flux_hourly_MAE": np.nan,
                                "flux_hourly_KGE": np.nan,
                                "flux_hourly_vol_utrack_km3": np.nan,
                                "flux_hourly_vol_era5_km3": np.nan,
                                "flux_hourly_dV_pct": np.nan,
                            }
                        )

            if ENABLE_PROFILING:
                t0 = time.perf_counter()
            run_budget_step(
                parcels,
                fraction_grid,
                m.lat0,
                m.dlat_deg,
                m.lon0,
                m.dlon_deg,
                m.nlat,
                m.nlon,
            )

            if do_accumulate:
                if SAVE_HOURLY_METRICS and validation_mode:
                    accumulate_deposition(parcels, hourly_output_map, thread_maps)
                    hourly_era5_flux += flux_grid * dt_sec * m.surface_areas
                    hourly_substep_count += 1
                    if hourly_substep_count == steps_per_hour:
                        output_map += hourly_output_map
                        if len(hourly_metrics_records) > 0:
                            hr, hrmse, hmae, hkge, hvu, hve, hdv = (
                                compute_area_weighted_metrics_numba(
                                    hourly_output_map, hourly_era5_flux, stat_area_m2
                                )
                            )
                            rec = hourly_metrics_records[-1]
                            rec["flux_hourly_r"] = hr
                            rec["flux_hourly_RMSE"] = hrmse
                            rec["flux_hourly_MAE"] = hmae
                            rec["flux_hourly_KGE"] = hkge
                            rec["flux_hourly_vol_utrack_km3"] = hvu
                            rec["flux_hourly_vol_era5_km3"] = hve
                            rec["flux_hourly_dV_pct"] = hdv
                        hourly_output_map.fill(0.0)
                        hourly_era5_flux.fill(0.0)
                        hourly_substep_count = 0
                else:
                    accumulate_deposition(parcels, output_map, thread_maps)
            if ENABLE_PROFILING:
                time_acc_budg += time.perf_counter() - t0

            if ENABLE_PROFILING:
                t0 = time.perf_counter()
            if not SAVE_TRAJECTORIES:
                num_active = int(
                    run_global_cleanup_step(parcels, tracking_duration_days)
                )

            else:
                active_mask = parcels[:, 11] > 0
                active_indices = np.where(active_mask)[0]
                if len(active_indices) > 0:
                    active_parcels = parcels[active_indices]
                    age_in_seconds = np.abs(active_parcels[:, 5] - active_parcels[:, 6])
                    old_mask_active = age_in_seconds > (
                        tracking_duration_days * 86400.0
                    )

                    orig_mst = active_parcels[:, 4]
                    safe_orig = np.where(orig_mst > 0, orig_mst, 1.0)
                    dry_mask_active = (active_parcels[:, 3] / safe_orig) < 0.01
                    dry_mask_active[orig_mst == 0] = True
                    dead_mask_active = dry_mask_active | old_mask_active

                    dead_indices = active_indices[dead_mask_active]

                    if len(dead_indices) > 0:
                        dead_parcels = parcels[dead_indices].copy()
                        dead_parcels[:, 11] = 0.0

                        old_dead_local_mask = old_mask_active[dead_mask_active]
                        dead_parcels[old_dead_local_mask, 11] = -1.0
                        parcels_history_list.append(dead_parcels)

                    parcels[dead_indices, 11] = 0.0
                    num_active = len(active_indices) - len(dead_indices)
                else:
                    num_active = 0

            if ENABLE_PROFILING:
                time_acc_clean += time.perf_counter() - t0

        if SAVE_TRAJECTORIES and curr_date.minute == 0 and curr_date.hour % 6 == 0:
            active_mask = parcels[:, 11] > 0
            num_active = np.count_nonzero(active_mask)
            if num_active > 0:
                traj_data = parcels[active_mask][:, [0, 1, 2, 3, 5, 12]]
                df_traj = pd.DataFrame(
                    traj_data, columns=["lat", "lon", "lev", "mst", "time", "id"]
                )
                df_traj["time"] = pd.to_datetime(
                    ref_timestamp + df_traj["time"].astype(np.float64), unit="s"
                )

                fname = f"traj_{curr_date.strftime('%Y%m%d_%H%M')}.parquet"
                df_traj.to_parquet(os.path.join(traj_dir, fname), engine="pyarrow")

        if curr_date.minute == 0:
            status = (
                "VAL"
                if (validation_mode and do_accumulate)
                else ("INIT" if validation_mode else "STD")
            )

            current_active = num_active
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] {curr_date} [{status}] | Active: {current_active} | Rel: {total_released/10**3:.2e}"
            )

            if ENABLE_PROFILING:
                time_acc_hour_total += time.perf_counter() - t_iter_start
                accounted_s = (
                    time_acc_buf_load
                    + time_acc_meteo_prep
                    + time_acc_create
                    + time_acc_insert
                    + time_acc_adv
                    + time_acc_agg
                    + time_acc_budg
                    + time_acc_clean
                )
                time_acc_overhead = max(0.0, time_acc_hour_total - accounted_s)

                profiling_records.append(
                    {
                        "Date": curr_date,
                        "Phase": status,
                        "Active_Parcels": current_active,
                        "Setup_s (Startup)": setup_time_s if is_first_profile_row else 0.0,
                        "Buffer_Load_s (Download)": time_acc_buf_load,
                        "Meteo_Prep_s (Temporal_Interp)": time_acc_meteo_prep,
                        "Create_s (Release)": time_acc_create,
                        "Insert_s (Pooling)": time_acc_insert,
                        "Advect_s (Advection)": time_acc_adv,
                        "Aggreg_s (Validation)": time_acc_agg,
                        "Budget_s (Deposition)": time_acc_budg,
                        "Clean_s (Cleanup)": time_acc_clean,
                        "Overhead_s (Bookkeeping)": time_acc_overhead,
                        "Step_Total_s (Total)": time_acc_hour_total,
                        "Save_s (Output)": 0.0,
                    }
                )
                is_first_profile_row = False

                time_acc_buf_load = 0.0
                time_acc_meteo_prep = 0.0
                time_acc_create = 0.0
                time_acc_insert = 0.0
                time_acc_adv = 0.0
                time_acc_agg = 0.0
                time_acc_budg = 0.0
                time_acc_clean = 0.0
                time_acc_hour_total = 0.0
        elif ENABLE_PROFILING:
            time_acc_hour_total += time.perf_counter() - t_iter_start

        curr_date += time_step

    # Flush any partial trailing hourly_output_map into output_map (safety guard)
    if SAVE_HOURLY_METRICS and validation_mode and hourly_substep_count > 0:
        output_map += hourly_output_map
        hourly_output_map.fill(0.0)
        hourly_substep_count = 0

    # Flush trailing sub-hourly profiling accumulators (e.g., 23:15–23:45 in forward mode)
    if ENABLE_PROFILING and time_acc_hour_total > 0.0:
        final_status = (
            "VAL"
            if (validation_mode and do_accumulate)
            else ("INIT" if validation_mode else "STD")
        )
        final_active = num_active
        accounted_s = (
            time_acc_buf_load
            + time_acc_meteo_prep
            + time_acc_create
            + time_acc_insert
            + time_acc_adv
            + time_acc_agg
            + time_acc_budg
            + time_acc_clean
        )
        time_acc_overhead = max(0.0, time_acc_hour_total - accounted_s)
        profiling_records.append(
            {
                "Date": simulation_end_date,
                "Phase": final_status,
                "Active_Parcels": final_active,
                "Setup_s (Startup)": setup_time_s if is_first_profile_row else 0.0,
                "Buffer_Load_s (Download)": time_acc_buf_load,
                "Meteo_Prep_s (Temporal_Interp)": time_acc_meteo_prep,
                "Create_s (Release)": time_acc_create,
                "Insert_s (Pooling)": time_acc_insert,
                "Advect_s (Advection)": time_acc_adv,
                "Aggreg_s (Validation)": time_acc_agg,
                "Budget_s (Deposition)": time_acc_budg,
                "Clean_s (Cleanup)": time_acc_clean,
                "Overhead_s (Bookkeeping)": time_acc_overhead,
                "Step_Total_s (Total)": time_acc_hour_total,
                "Save_s (Output)": 0.0,
            }
        )

    m.close()
    print(f"Simulation completed in {time.perf_counter() - sim_wall_start:.1f}s.")

    # Account for residual airborne moisture at end of validation window
    if validation_mode and num_active > 0:
        valid_parcels_mask = parcels[:, 11] == 1.0
        residual_moisture = float(
            np.sum(parcels[valid_parcels_mask, 3], dtype=np.float64)
        )
        total_released -= residual_moisture
        print(
            f"  -> Validation Window End: Subtracted {residual_moisture/10**3:.2e} m3 (still in the atmosphere)."
        )

    if total_released < 0:
        total_released = 0.0

    # Output generation
    # ------------------------------
    t_save_start = time.perf_counter() if ENABLE_PROFILING else 0.0
    if SAVE_TRAJECTORIES:
        print("Exporting parcel history...")
        final_active_mask = parcels[:, 11] > 0
        if np.any(final_active_mask):
            parcels[final_active_mask, 11] = 1.0
            parcels_history_list.append(parcels[final_active_mask])

        if len(parcels_history_list) > 0:
            full_history = np.concatenate(parcels_history_list, axis=0)
            df_hist = pd.DataFrame(full_history, columns=cols)
            df_hist["time"] = ref_timestamp + df_hist["time"].astype(np.float64)
            df_hist["start_time"] = ref_timestamp + df_hist["start_time"].astype(
                np.float64
            )
            out_name = os.path.join(
                output_dir,
                f"UTrack_parcels_{YEAR}_{MONTH:02d}_{dir_str}_SP.parquet",
            )
            df_hist.to_parquet(out_name, engine="pyarrow")
            print(f"Parquet saved: {out_name}")

    output_raw = output_map

    sum_raw = np.sum(output_raw)
    scaling_factor = 1.0

    if total_released > 0 and sum_raw > 0:
        scaling_factor = sum_raw / total_released
        print(f"Identification Factor (Global Balance): {scaling_factor:.4f}")
    else:
        print("Warning: Identification factor set to 1.0 (Zero release or deposition)")

    dir_str = "fwd" if forward_tracking else "bwd"

    if singlepoint:
        type_str = f"SP_{single_point_coords[0]}_{single_point_coords[1]}"
    elif global_mask:
        type_str = "Global"
    else:
        type_str = "Regional"

    config_basename = os.path.splitext(os.path.basename(args.config))[0]
    interp_str = "interp" if USE_SPATIAL_INTERPOLATION else "nointerp"
    tinterp_str = "" if USE_TEMPORAL_INTERPOLATION else "_noTinterp"
    now_str = "" if USE_VERTICAL_VELOCITY else "_noW"
    lev_str = (
        ""
        if VERTICAL_LEVELS_LIST == ERA5_PRESSURE_LEVELS_25
        else f"_{len(VERTICAL_LEVELS_LIST)}lev"
    )
    val_str = "_val" if validation_mode else ""
    df_str = "_DF" if (validation_mode and DOMAIN_FILLING) else ""
    hm_str = "_HM" if USE_HYDROMETEORS else ""
    output_filename = os.path.join(
        output_dir,
        f"UTrack_{YEAR}_{MONTH:02d}_{dir_str}_{type_str}_{config_basename}_{interp_str}{tinterp_str}{val_str}{df_str}{hm_str}{now_str}{lev_str}.nc",
    )

    data_vars = {
        "raw_identified": (("lat", "lon"), output_raw),
    }
    coords = {
        "lat": ("lat", m.lats),
        "lon": ("lon", m.lons),
    }

    if validation_mode:
        snap_time_coords = [np.datetime64(d) for d in snapshot_dates]
        coords["snapshot"] = ("snapshot", snap_time_coords)
        data_vars.update(
            {
                "reference_output_ERA5": (("lat", "lon"), reference_map_output),
                "reference_input_ERA5": (("lat", "lon"), reference_map_input),
                "tot_lagrangian_tcw": (("lat", "lon"), tot_lagrangian_tcw),
                "tot_era5_tcw": (("lat", "lon"), tot_era5_tcw),
                "snap_lag_tcw": (("snapshot", "lat", "lon"), snap_lag_tcw),
                "snap_era5_tcw": (("snapshot", "lat", "lon"), snap_era5_tcw),
                "snap_era5_flux": (("snapshot", "lat", "lon"), snap_era5_flux),
                "snap_lag_flux": (("snapshot", "lat", "lon"), snap_lag_flux),
            }
        )

    if SAVE_PARCEL_DENSITY:
        coords["level"] = ("level", m.levels)
        data_vars.update(
            {
                "dp": (("level",), m.dp),
                "tot_parcel_count_2d": (("lat", "lon"), tot_parcel_count_2d),
                "tot_parcel_count_zonal": (("level", "lat"), tot_parcel_count_zonal),
                "tot_parcel_moisture_zonal": (("level", "lat"), tot_parcel_moisture_zonal),
                "tot_era5_moisture_zonal": (("level", "lat"), tot_era5_moisture_zonal),
            }
        )

    df_hourly_metrics = None
    if SAVE_HOURLY_METRICS and len(hourly_metrics_records) > 0:
        df_hourly_metrics = (
            pd.DataFrame(hourly_metrics_records)
            .sort_values("Date")
            .reset_index(drop=True)
        )
        coords["time_hourly"] = (
            "time_hourly",
            [np.datetime64(d) for d in df_hourly_metrics["Date"]],
        )
        for col_m in df_hourly_metrics.columns:
            if col_m == "Date":
                continue
            dtype_m = np.int64 if col_m == "Active_Parcels" else np.float64
            data_vars[f"hourly_{col_m}"] = (
                ("time_hourly",),
                df_hourly_metrics[col_m].to_numpy(dtype=dtype_m),
            )

    ds_out = xr.Dataset(data_vars, coords=coords)

    ds_out.lat.attrs["units"] = "degrees_north"
    ds_out.lon.attrs["units"] = "degrees_east"

    ds_out.raw_identified.attrs["long_name"] = (
        "Diagnosed moisture volume (mm*m2 from source)"
    )
    ds_out.raw_identified.attrs["units"] = "mm * m2"

    if validation_mode:
        ds_out.reference_output_ERA5.attrs["long_name"] = (
            "Total Reference output (ERA5 P if fwd, ET if bwd) accumulated during validation period"
        )
        ds_out.reference_output_ERA5.attrs["units"] = "mm * m2"

        ds_out.reference_input_ERA5.attrs["long_name"] = (
            "Total Reference input (ERA5 ET if fwd, P if bwd) accumulated during validation period"
        )
        ds_out.reference_input_ERA5.attrs["units"] = "mm * m2"

        ds_out.tot_lagrangian_tcw.attrs["long_name"] = (
            "Cumulative Lagrangian column Moisture Volume content"
        )
        ds_out.tot_lagrangian_tcw.attrs["units"] = "mm * m2"

        ds_out.tot_era5_tcw.attrs["long_name"] = (
            "Cumulative ERA5 Total Column Water Content"
        )
        ds_out.tot_era5_tcw.attrs["units"] = "mm * m2"

        ds_out.snap_lag_tcw.attrs["long_name"] = "Lagrangian TCW Snapshot"
        ds_out.snap_lag_tcw.attrs["units"] = "mm * m2"

        ds_out.snap_era5_tcw.attrs["long_name"] = "ERA5 TCW Snapshot"
        ds_out.snap_era5_tcw.attrs["units"] = "mm * m2"

        ds_out.snap_era5_flux.attrs["long_name"] = (
            "Instantaneous ERA5 reference volume (P if fwd, E if bwd)"
        )
        ds_out.snap_era5_flux.attrs["units"] = "mm * m2"

        ds_out.snap_lag_flux.attrs["long_name"] = "Instantaneous Model diagnosed volume"
        ds_out.snap_lag_flux.attrs["units"] = "mm * m2"

    if SAVE_PARCEL_DENSITY:
        ds_out.level.attrs["units"] = "hPa"
        ds_out.level.attrs["long_name"] = "ERA5 pressure level"
        ds_out.dp.attrs["units"] = "hPa"
        ds_out.dp.attrs["long_name"] = "Pressure-layer thickness"
        ds_out.tot_parcel_count_2d.attrs["units"] = "count"
        ds_out.tot_parcel_count_2d.attrs["long_name"] = (
            "Hourly-summed active parcel count per grid cell (divide by Density_Samples for hourly mean)"
        )
        ds_out.tot_parcel_count_zonal.attrs["units"] = "count"
        ds_out.tot_parcel_count_zonal.attrs["long_name"] = (
            "Hourly-summed active parcel count binned by (pressure level, latitude)"
        )
        ds_out.tot_parcel_moisture_zonal.attrs["units"] = "mm * m2"
        ds_out.tot_parcel_moisture_zonal.attrs["long_name"] = (
            "Hourly-summed active parcel moisture volume binned by (pressure level, latitude)"
        )
        ds_out.tot_era5_moisture_zonal.attrs["units"] = "mm * m2"
        ds_out.tot_era5_moisture_zonal.attrs["long_name"] = (
            "Hourly-summed ERA5 above-ground water-vapor volume (q * dp / g * area) binned by (pressure level, latitude)"
        )

    ds_out.attrs["Title"] = "UTrack Lagrangian atmospheric moisture tracking output"
    ds_out.attrs["History"] = f"Created {datetime.now().isoformat(timespec='seconds')}"
    ds_out.attrs["Config_File"] = os.path.basename(args.config)
    ds_out.attrs["Direction"] = dir_str
    ds_out.attrs["Simulation_Year"] = YEAR
    ds_out.attrs["Simulation_Month"] = MONTH
    ds_out.attrs["Simulation_Mode"] = "Validation" if validation_mode else "Standard"

    if forward_tracking:
        ds_out.attrs["Release_Period"] = f"{sim_start_date} to {release_limit_date}"
        ds_out.attrs["Tracking_Period"] = f"{sim_start_date} to {simulation_end_date}"
    else:
        ds_out.attrs["Release_Period"] = (
            f"{release_limit_date} to {sim_start_date} (Backward)"
        )
        ds_out.attrs["Tracking_Period"] = (
            f"{simulation_end_date} to {sim_start_date} (Backward)"
        )

    if validation_mode:
        ds_out.attrs["Validation_Period"] = f"{target_start} to {target_end}"

    ds_out.attrs["Mode"] = "Single Point" if singlepoint else ("Global Mask" if global_mask else "Regional Mask")
    ds_out.attrs["Tracking_Duration_Days"] = tracking_duration_days
    ds_out.attrs["Dt_Hours"] = dt_hours
    ds_out.attrs["Parcels_Per_Mm"] = parcels_per_mm
    ds_out.attrs["Max_Parcels"] = MAX_PARCELS
    ds_out.attrs["Start_From_Surface"] = int(START_FROM_SURFACE)
    ds_out.attrs["Use_Surface_Pressure"] = int(USE_SURFACE_PRESSURE)
    ds_out.attrs["Use_Mixing"] = int(USE_MIXING)
    ds_out.attrs["Mixing_Timescale_s"] = MIXING_TIMESCALE
    ds_out.attrs["Use_Vertical_Velocity"] = int(USE_VERTICAL_VELOCITY)
    ds_out.attrs["Vertical_Levels"] = int(len(VERTICAL_LEVELS_LIST))
    ds_out.attrs["Spatial_Interpolation"] = (
        "trilinear" if USE_SPATIAL_INTERPOLATION else "nearest_neighbor"
    )
    ds_out.attrs["Temporal_Interpolation"] = (
        "linear" if USE_TEMPORAL_INTERPOLATION else "none"
    )
    ds_out.attrs["Hydrometeors"] = "CLWC+CIWC" if USE_HYDROMETEORS else "None"
    ds_out.attrs["Initialization_Method"] = (
        "Domain-Filling (TCW)"
        if (validation_mode and DOMAIN_FILLING)
        else (f"{tracking_duration_days}-day Initialization" if validation_mode else "None")
    )
    ds_out.attrs["Grid_Resolution_deg"] = float(abs(m.dlat_deg))
    ds_out.attrs["Save_Parcel_Density"] = int(SAVE_PARCEL_DENSITY)
    if SAVE_PARCEL_DENSITY:
        ds_out.attrs["Density_Samples"] = int(n_density_samples)
    ds_out.attrs["Save_Hourly_Metrics"] = int(SAVE_HOURLY_METRICS)
    ds_out.attrs["Save_Trajectories"] = int(SAVE_TRAJECTORIES)
    ds_out.attrs["Total_Net_Released_mm_m2"] = float(total_released)
    ds_out.attrs["Total_Diagnosed_mm_m2"] = float(sum_raw)
    ds_out.attrs["Identification_Factor"] = float(scaling_factor)

    if singlepoint:
        ds_out.attrs["Point_Coords"] = f"{single_point_coords}"

    ds_out.to_netcdf(output_filename)
    print(f"Output NetCDF saved: {output_filename}")

    if df_hourly_metrics is not None:
        hmet_filename = os.path.join(
            output_dir,
            f"UTrack_HourlyMetrics_{YEAR}_{MONTH:02d}_{dir_str}_{type_str}_{config_basename}_{interp_str}{tinterp_str}{val_str}{df_str}{hm_str}{now_str}{lev_str}.csv",
        )
        df_hourly_metrics.to_csv(hmet_filename, index=False)
        print(
            f"Hourly metrics CSV saved ({len(df_hourly_metrics)} hours): {hmet_filename}"
        )

    # Exporting profiling times (only when ENABLE_PROFILING is True)
    if ENABLE_PROFILING and len(profiling_records) > 0:
        save_time_s = time.perf_counter() - t_save_start
        profiling_records[-1]["Save_s (Output)"] = save_time_s

        df_prof = pd.DataFrame(profiling_records)
        prof_filename = os.path.join(
            output_dir,
            f"UTrack_Profiling_{YEAR}_{MONTH:02d}_{dir_str}_{type_str}_{config_basename}_{interp_str}{tinterp_str}{val_str}{df_str}{hm_str}{now_str}{lev_str}.csv",
        )
        df_prof.to_csv(prof_filename, index=False)
        print(f"Profiling data saved to: {prof_filename}")

        total_wall_s = time.perf_counter() - sim_wall_start
        timer_cols = [
            "Setup_s (Startup)",
            "Buffer_Load_s (Download)",
            "Meteo_Prep_s (Temporal_Interp)",
            "Create_s (Release)",
            "Insert_s (Pooling)",
            "Advect_s (Advection)",
            "Aggreg_s (Validation)",
            "Budget_s (Deposition)",
            "Clean_s (Cleanup)",
            "Overhead_s (Bookkeeping)",
            "Save_s (Output)",
        ]
        print(f"\n--- Performance Summary (Total Wall Time: {total_wall_s:.1f}s) ---")
        for col in timer_cols:
            col_sum = float(df_prof[col].sum())
            pct = (100.0 * col_sum / total_wall_s) if total_wall_s > 0 else 0.0
            print(f"  {col:<30s}: {col_sum:8.2f}s ({pct:5.1f}%)")


if __name__ == "__main__":
    main()
