#!/usr/bin/env bash
#SBATCH --job-name=UTrack
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --threads-per-core=1
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=log/utrack_%j.log
#SBATCH --error=log/utrack_%j.err
#
# Adapt cluster-specific directives to your HPC environment:
# #SBATCH --partition=your_partition
# #SBATCH --account=your_account
# #SBATCH --mail-type=END,FAIL
# #SBATCH --mail-user=your.email@example.com
#
# Usage (from repository root; create ./log directory first: mkdir -p log):
#   sbatch slurm/SLURM_utrack.sh [CONFIG_FILE] [PYTHON_SCRIPT] [YEAR] [MONTH] [EXTRA_ARGS...]
#
# Examples:
#   sbatch slurm/SLURM_utrack.sh configs/config_utrack.yml src/UTrack_tracking.py 2024 05 --direction fwd
#   sbatch slurm/SLURM_utrack.sh configs/config_utrack.yml src/UTrack_tracking.py 2024 05 --direction bwd

set -euo pipefail

# ===================================================================
# ENVIRONMENT SETUP (adapt to your Conda or venv installation)
# ===================================================================
echo "Job running on node: ${SLURMD_NODENAME:-$(hostname)}"
echo "Resources: ${SLURM_CPUS_PER_TASK:-1} CPUs, ${SLURM_MEM_PER_NODE:-N/A} MB RAM"

# Option A: Conda environment
# module purge
# module load miniconda3
if command -v conda >/dev/null 2>&1; then
    CONDA_BASE=$(conda info --base)
    # shellcheck disable=SC1091
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate utrack_env
fi

# Option B: Python virtual environment (uncomment if using venv instead of Conda)
# source .venv/bin/activate

# ===================================================================
# THREADING / NUMBA CONFIGURATION
# ===================================================================
# Align Numba/OpenMP threads to the allocated SLURM CPU count
THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS="$THREADS"
export NUMBA_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"

# ===================================================================
# SIMULATION EXECUTION
# ===================================================================
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p log

CONFIG_FILE=${1:-"configs/config_utrack.yml"}
PYTHON_SCRIPT=${2:-"src/UTrack_tracking.py"}
YEAR=${3:-2024}
MONTH=${4:-05}
EXTRA_ARGS=("${@:5}")

echo "----------------------------------------------------------------"
echo "Starting UTrack Simulation"
echo "Script : $PYTHON_SCRIPT"
echo "Config : $CONFIG_FILE | Date: ${YEAR}-${MONTH}"
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
    echo "Extra  : ${EXTRA_ARGS[*]}"
fi
echo "----------------------------------------------------------------"

python3 -u "$PYTHON_SCRIPT" \
    --config "$CONFIG_FILE" \
    --year "$YEAR" \
    --month "$MONTH" \
    "${EXTRA_ARGS[@]}"

echo "----------------------------------------------------------------"
echo "UTrack job completed."
echo "----------------------------------------------------------------"
