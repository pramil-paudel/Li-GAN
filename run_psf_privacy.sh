
#!/bin/bash

#SBATCH --job-name=psf_privacy
#SBATCH --partition=intel
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=psf_privacy_%j.out
#SBATCH --error=psf_privacy_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# Activate your Python environment here if necessary
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate YOUR_ENV

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export MPLBACKEND=Agg

# CPU-only execution
export CUDA_VISIBLE_DEVICES=""

DATA_ROOT="/scratch/p522p287/DATA/STEN_DATA_LENSLESS"
SPLIT_JSON="training/rice_flatcam_lensless__v3_global_original_loss/split.json"

mkdir -p results/psf_privacy_imagenet
mkdir -p results/flatcam_psf_privacy
mkdir -p logs

echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"
echo "Python: $(which python3)"
echo "========================================"

# Verify required files
for f in simulated_psf_privacy.py \
         flatcam_psf_privacy.py \
         flatcam_calibdata.mat \
         "$SPLIT_JSON"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: Missing required file: $f"
        exit 1
    fi
done

# Verify dataset directories
test -d "$DATA_ROOT/IMAGENET_STEGO_SUBSET"
test -d "$DATA_ROOT/RICE_FLATCAM/fc_captures"

# ========================================
# Experiment 1: Simulated PSF privacy
# ========================================

srun --exclusive --exact \
    --nodes=1 --ntasks=1 --cpus-per-task=8 \
    --cpu-bind=cores \
    python3 -u simulated_psf_privacy.py \
    --root "$DATA_ROOT/IMAGENET_STEGO_SUBSET" \
    --max-images 100 \
    --seed 42 \
    --trials 3 \
    --visuals 10 \
    --methods direct v7 \
    --device cpu \
    --output results/psf_privacy_imagenet \
    > "logs/simulated_psf_${SLURM_JOB_ID}.log" 2>&1 &

PID_SIM=$!

# ========================================
# Experiment 2: Real FlatCam privacy
# ========================================

srun --exclusive --exact \
    --nodes=1 --ntasks=1 --cpus-per-task=8 \
    --cpu-bind=cores \
    python3 -u flatcam_psf_privacy.py \
    --captures "$DATA_ROOT/RICE_FLATCAM/fc_captures" \
    --calib flatcam_calibdata.mat \
    --split-json "$SPLIT_JSON" \
    --max-images 100 \
    --seed 42 \
    --trials 3 \
    --random-count 20 \
    --visuals 10 \
    --lambda-reg 0.0003 \
    --device cpu \
    --output results/flatcam_psf_privacy \
    > "logs/flatcam_psf_${SLURM_JOB_ID}.log" 2>&1 &

PID_REAL=$!

# Wait for both experiments and capture exit status
STATUS_SIM=0
STATUS_REAL=0

wait "$PID_SIM" || STATUS_SIM=$?
wait "$PID_REAL" || STATUS_REAL=$?

echo "========================================"
echo "Finished: $(date)"
echo "Simulated exit status: $STATUS_SIM"
echo "FlatCam exit status: $STATUS_REAL"
echo "========================================"

# Display final results
if [[ -f results/psf_privacy_imagenet/summary.md ]]; then
    echo "SIMULATED PSF PRIVACY RESULTS"
    cat results/psf_privacy_imagenet/summary.md
fi

if [[ -f results/flatcam_psf_privacy/summary.md ]]; then
    echo "REAL FLATCAM PRIVACY RESULTS"
    cat results/flatcam_psf_privacy/summary.md
fi

if (( STATUS_SIM != 0 || STATUS_REAL != 0 )); then
    echo "ERROR: One or more experiments failed."
    exit 1
fi

echo "Both experiments completed successfully."