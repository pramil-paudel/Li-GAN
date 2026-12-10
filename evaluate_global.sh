#!/bin/bash
#SBATCH --job-name=eval_trpsteg
#SBATCH --partition=gpu-a100,gpu-l40s,gpu-v100,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# Activate Python environment
source /scratch/p522p287/ENV/bin/activate

# CPU configuration
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

# Dataset and model configuration
DATA_ROOT="/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS"

MODEL_DIR="training/new_hiding_and_revealing_network_global_imagenet_lensless__trpsteg_v2"

VARIANT="trpsteg_v2"

OUTPUT_DIR="results/eval_trpsteg_${SLURM_JOB_ID}"

mkdir -p logs

echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Partition: $SLURM_JOB_PARTITION"
echo "CPU cores: $SLURM_CPUS_PER_TASK"
echo "Started: $(date)"
echo "Python: $(which python3)"
echo "Model: $MODEL_DIR"
echo "Variant: $VARIANT"
echo "Output: $OUTPUT_DIR"
echo "========================================"

# Verify GPU availability
nvidia-smi

python3 -c '
import torch
assert torch.cuda.is_available(), "ERROR: CUDA is unavailable"
print("GPU:", torch.cuda.get_device_name(0))
'

# Verify required scripts and checkpoints
for f in evaluate_v3.py \
         run_stego_v3.py \
         "$MODEL_DIR/checkPoints/netH.pth" \
         "$MODEL_DIR/checkPoints/netR.pth"; do

    if [[ ! -f "$f" ]]; then
        echo "ERROR: Missing required file: $f"
        exit 1
    fi

    echo "Verified: $f"
done

# Verify all three datasets
for dataset in IMAGENET_STEGO_SUBSET \
               DIV2K_STEN \
               STEN_DATA_COCO_SUBSET; do

    for split in train validation test; do
        for folder in cover secret secret_lensless; do

            if [[ ! -d "$DATA_ROOT/$dataset/${split}_${folder}" ]]; then
                echo "ERROR: Missing directory:"
                echo "$DATA_ROOT/$dataset/${split}_${folder}"
                exit 1
            fi

        done
    done

    echo "Dataset verified: $dataset"
done

# ========================================
# Evaluate TRPSteg-L
# ========================================

STATUS=0

srun --exclusive --exact \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --gres=gpu:1 \
    --cpu-bind=cores \
    python3 -u evaluate_v3.py \
        --variant "$VARIANT" \
        --run-dir "$MODEL_DIR" \
        --datasets imagenet div2k coco \
        --conditions float 16bit 8bit \
        --max-images 500 \
        --bs 4 \
        --output "$OUTPUT_DIR" \
    2>&1 | tee "logs/eval_trpsteg_${SLURM_JOB_ID}.log" \
    || STATUS=$?

echo "========================================"
echo "Finished: $(date)"
echo "Evaluation exit status: $STATUS"
echo "Results: $OUTPUT_DIR"
echo "========================================"

if (( STATUS != 0 )); then
    echo "ERROR: TRPSteg-L evaluation failed."
    exit "$STATUS"
fi

echo "All three datasets evaluated successfully."