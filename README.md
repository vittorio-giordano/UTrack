# UTrack: Lagrangian Atmospheric Moisture Tracking Model
[![GitHub release](https://img.shields.io/github/v/release/vittorio-giordano/UTrack.svg)](https://github.com/vittorio-giordano/UTrack/releases)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22706884.svg)](https://doi.org/10.5281/zenodo.22706884)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-brightgreen.svg)](https://www.python.org/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

UTrack is a Lagrangian atmospheric moisture tracking model designed to diagnose upwind surface evaporative moisture sources (precipitationshed) and downwind precipitation sinks (evaporationshed) from global ERA5 atmospheric reanalysis fields.

The 2.1.0 version refactors the computational architecture and array operations using Numba JIT multi-threading and cloud-native chunked data streaming, maintaining physical consistency while reducing memory consumption and runtime, and implements the global validation and performance assessment framework presented in Giordano et al. (2026).

![Conceptual illustration of UTrack forward and backward moisture tracking](docs/UTrack_scheme.png)

---

## Citation

If you use this model, code, or validation dataset in your research, please cite our validation study, the software and dataset archives, and the original UTrack model paper:

**Validation Framework & UTrack Evaluation:**
> Giordano, V., Ridolfi, L., Staal, A., Tuninetti, M., and Laio, F. (2026). *Novel validation and performance assessment framework for atmospheric moisture tracking approaches: the case of UTrack*. Geoscientific Model Development (under review).

**Software & Validation Dataset Archive (Zenodo `v1.1.0`):**
> Giordano, V. (2026). *UTrack Lagrangian atmospheric moisture tracking model - code and validation routines for "Novel validation and performance assessment framework for atmospheric moisture tracking approaches: the case of UTrack"* (Dataset v1.1.0 / Software v2.1.0). Zenodo. https://doi.org/10.5281/zenodo.22706884

**GitHub Repository (`v2.1.0`):**
> https://github.com/vittorio-giordano/UTrack

**Original UTrack Model:**
* **Reference Paper:** Tuinenburg, O. A. and Staal, A.: *Tracking the global flows of atmospheric moisture and associated uncertainties*, Hydrol. Earth Syst. Sci., 24, 2419–2435, https://doi.org/10.5194/hess-24-2419-2020, 2020.
* **Original Repository:** https://github.com/ObbeTuinenburg/UTrack-atmospheric-moisture

---

## Key Features

* **High-Performance Numba Architecture:** Parallel in-place sub-hourly meteorological field preparation, parcel advection, moisture identification, TCW accumulation, and bounded Dask workers for Zarr buffer loads.
* **Flexible ERA5 Forcing:** Streams hourly 0.25° ERA5 fields directly from Google Cloud ARCO-ERA5 (`era5.source: "google_cloud"`) with no local storage required, or reads from a local ERA5 Zarr store (`era5.source: "local_zarr"`).
* **Validation & Online Diagnostics:** Implements the Giordano et al. (2026) validation framework.
* **Unified YAML-Driven Pipeline:** All baseline and sensitivity configurations from Giordano et al. (2026) are consolidated into a single driver ([src/UTrack_tracking.py](src/UTrack_tracking.py)), kernel library ([src/UTrack_functions.py](src/UTrack_functions.py)), and configuration file ([configs/config_utrack.yml](configs/config_utrack.yml)), with CLI direction overrides (`--direction {fwd,bwd}`).

---

## Repository Structure

```text
UTrack/
├── configs/
│   └── config_utrack.yml                                   # Unified YAML configuration (domain, tracking, physics, numerics, diagnostics, ERA5)
├── docs/
│   ├── Supplementary_information_UTrack_documentation.pdf  # Supplementary model documentation (to be updated upon manuscript acceptance)
│   └── UTrack_scheme.png                                   # Conceptual schematic of forward and backward moisture tracking
├── masks/
│   └── ERA5_land_sea_mask.nc                               # Example ERA5 regional land-sea mask
├── notebooks/
│   ├── notebooks_requirements.txt                          # Plotting and manuscript reproduction dependencies
│   └── reproduce_figures_and_tables.ipynb                  # Reproduces all manuscript figures and Tables 1, A1, A2, and A3
├── output/
│   └── README.md                                           # Default output directory (with Zenodo dataset reference)
├── slurm/
│   └── SLURM_utrack.sh                                     # Portable SLURM batch submission script for HPC clusters
├── src/
│   ├── UTrack_tracking.py                                  # Main CLI simulation driver
│   └── UTrack_functions.py                                 # Numba-JIT advection, vertical sampling, budget, and Meteo I/O kernels
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt                                        # Core model runtime dependencies
```

---

## Installation & Environment Setup

### 1. Clone the Repository
```bash
git clone https://github.com/vittorio-giordano/UTrack.git
cd UTrack
```

### 2. Set Up Python Environment (Python 3.10+)

**Option A: Using `venv` & `pip`**
```bash
python -m venv .venv

# Activate environment:
source .venv/bin/activate       # Linux / macOS
# .venv\Scripts\activate        # Windows

pip install -r requirements.txt
```

**Option B: Using Conda**
```bash
conda create -n utrack_env python=3.10 -y
conda activate utrack_env
pip install -r requirements.txt
```

To also run the manuscript figure and table reproduction notebook, install the plotting dependencies:
```bash
pip install -r notebooks/notebooks_requirements.txt
```

---

## Configuration & Running the Model

### Unified YAML Configuration
All simulation options are controlled via [configs/config_utrack.yml](configs/config_utrack.yml):

| Section | Key Parameters | Description |
| :--- | :--- | :--- |
| `domain` | `global_mask`, `singlepoint`, `single_point_coords`, `mask_file` | Release domain: global grid, single coordinate, or custom NetCDF mask (default: `masks/ERA5_land_sea_mask.nc`). |
| `tracking` | `forward_tracking`, `validation_mode`, `domain_filling`, `tracking_duration_days` | Forward (**evaporationshed**) vs. backward (**precipitationshed**) tracking, ERA5 validation mode, optional instantaneous Domain-Filling TCW initialization, and parcel lifetime (default `30` days). |
| `physics` | `start_from_surface`, `use_surface_pressure`, `use_mixing`, `mixing_timescale`, `use_vertical_velocity`, `vertical_levels`, `hydrometeors` | `"auto"` surface/vertical release (surface in forward, vertical $q \cdot \Delta p$ in backward), terrain masking, stochastic mixing timescale (`86400` s default), resolved $\omega$ toggle, vertical levels (`13` ARCO/WB2, `25` default, `37` full ERA5, or custom hPa list such as `8` levels), and optional cloud liquid/ice water (`CLWC + CIWC`). |
| `numerics` | `parcels_per_mm`, `dt_hours`, `max_parcels`, `use_spatial_interpolation`, `use_temporal_interpolation` | Parcel density, sub-hourly time step (`0.25` h default), pre-allocated object pool size, 3D trilinear vs. nearest-neighbor winds, and linear vs. hourly-step temporal state interpolation. |
| `system` | `output_dir`, `enable_profiling`, `save_parcel_density`, `save_hourly_metrics`, `save_trajectories` | Output directory and optional profiling CSV, 2D + zonal `(level, lat)` parcel/ERA5 moisture density, 744-h online area-weighted skill metrics (CSV + 1D NetCDF), and single-point Parquet trajectories. |
| `era5` | `source`, `path` | `"google_cloud"` (default anonymous ARCO-ERA5 streaming) or `"local_zarr"` with path to a local ERA5 `.zarr` store. |

### 1. Local Execution (Workstation / Laptop)
Run the tracking driver from the repository root, passing `--config`, `--year`, `--month`, and an optional `--direction {fwd,bwd}` override:

```bash
# Forward tracking (diagnose downwind precipitation sinks / evaporationshed)
python src/UTrack_tracking.py \
    --config configs/config_utrack.yml \
    --year 2024 \
    --month 5 \
    --direction fwd

# Backward tracking (diagnose upwind evaporative sources / precipitationshed)
python src/UTrack_tracking.py \
    --config configs/config_utrack.yml \
    --year 2024 \
    --month 5 \
    --direction bwd
```

#### Memory & Threading Notes
* The meteorological manager in [src/UTrack_functions.py](src/UTrack_functions.py) streams 24-hour ERA5 buffers into RAM (~40–48 GB recommended for global 25-level simulations; memory scales with `vertical_levels`, `hydrometeors`, and `max_parcels`). For local workstations with limited memory, this can be lowered to 6-hour chunks (requiring ~10 GB RAM) by modifying the `Meteo` class in [src/UTrack_functions.py](src/UTrack_functions.py) (specifically `_load_daily_buffer()` and `load_data()`).
* Control Numba/OpenMP and Dask buffer-loading concurrency via `NUMBA_NUM_THREADS` and `DASK_NUM_WORKERS` (automatically bounded to `[1, 32]` workers).

### 2. HPC Execution (SLURM Batch Job)
From the repository root, create the `log/` directory and submit [slurm/SLURM_utrack.sh](slurm/SLURM_utrack.sh) (adapt `#SBATCH --partition`, `--account`, and environment activation lines to your cluster):

```bash
mkdir -p log

# Forward simulation
sbatch slurm/SLURM_utrack.sh configs/config_utrack.yml src/UTrack_tracking.py 2024 05 --direction fwd

# Backward simulation
sbatch slurm/SLURM_utrack.sh configs/config_utrack.yml src/UTrack_tracking.py 2024 05 --direction bwd
```

---

## Reproducing Manuscript Figures & Tables

All figures and LaTeX/CSV tables (**Tables 1, A1, A2, and A3**) in Giordano et al. (2026)—including the 744-hour May 2024 validation skill time series and the global 2D spatial and vertical `(level, lat)` parcel/moisture distributions—can be reproduced directly with [notebooks/reproduce_figures_and_tables.ipynb](notebooks/reproduce_figures_and_tables.ipynb).

1. **Download the validation dataset (`v1.1.0`)** from Zenodo (https://doi.org/10.5281/zenodo.22706884) into a local directory (e.g., `./data/`). The archive contains **48 compressed CF-1.8 NetCDF files** covering:
   * All 12 months of 2024 (default baseline, backward and forward),
   * February 2016 (baseline, backward and forward), and
   * The complete May 2024 sensitivity suite (mixing timescale, vertical velocity, spatial/temporal interpolation, time step, 8/13/25/37 vertical levels, hydrometeors, and Domain-Filling initialization).
2. **Install notebook dependencies:**
   ```bash
   pip install -r notebooks/notebooks_requirements.txt
   ```
3. **Configure `DATA_DIR` and run:** Open [notebooks/reproduce_figures_and_tables.ipynb](notebooks/reproduce_figures_and_tables.ipynb), set `DATA_DIR` at the top of **Section 0** (or export `UTRACK_DATA_DIR=/path/to/zenodo_nc_dir`), and execute all cells sequentially. Generated figures and CSV/LaTeX tables are written to `./figures` and `./tables` (overridable via `UTRACK_FIGURES_DIR` and `UTRACK_TABLES_DIR`).

---

## License & Attribution

This software is distributed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE) for full terms.

* **Copyright (C) 2026** Vittorio Giordano and contributors (`vittorio-giordano/UTrack`).
* Derived from and preserving full attribution to the original **UTrack** atmospheric moisture tracking model by **Obbe A. Tuinenburg and Arie Staal** (2020, *HESS*, https://doi.org/10.5194/hess-24-2419-2020; https://github.com/ObbeTuinenburg/UTrack-atmospheric-moisture), also licensed under GNU GPL v3.0.
