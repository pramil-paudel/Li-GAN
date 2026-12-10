#!/bin/bash
#SBATCH --job-name=diffhide_profile
#SBATCH --partition=gpu-a100,gpu-l40s,gpu-v100,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
source /scratch/p522p287/ENV/bin/activate
cd /home/p522p287/scratch/CODE/Li-GAN
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
nvidia-smi
srun python3 -u profile_architectures.py --output "results/computational_efficiency_${SLURM_JOB_ID}" --batches 1 4 8
