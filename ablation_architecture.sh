#!/bin/bash
#SBATCH --job-name=dh_noest_eval
#SBATCH --partition=gpu-a100,gpu-l40s,gpu-v100,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

source /scratch/p522p287/ENV/bin/activate
cd /home/p522p287/scratch/CODE/Li-GAN

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLBACKEND=Agg

RUN_DIR="training/diffhide_controlled__lensless__v3_global__noest"
OUTPUT="results/architecture_ablation/noest_${SLURM_JOB_ID}"

srun python3 -u evaluate_diffhide_experiment.py \
    --run-dir "$RUN_DIR" \
    --output "$OUTPUT" \
    --max-images 500 \
    --bs 4