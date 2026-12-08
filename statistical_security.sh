#!/bin/bash
#SBATCH --job-name=stat_security
#SBATCH --partition=intel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

source /scratch/p522p287/ENV/bin/activate

cd /home/p522p287/scratch/CODE/Li-GAN

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_VISIBLE_DEVICES=""
export MPLBACKEND=Agg

mkdir -p logs

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"

srun --exclusive --exact \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=16 \
    --cpu-bind=cores \
    python3 -u evaluate_statistical_security.py \
    2>&1 | tee logs/stat_security_${SLURM_JOB_ID}.log

echo "End time: $(date)"