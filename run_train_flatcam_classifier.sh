#!/bin/bash
#SBATCH --job-name=flatcam_cls
#SBATCH --partition=gpu-a100,gpu-l40s,gpu-v100,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
source /scratch/p522p287/ENV/bin/activate
cd /home/p522p287/scratch/CODE/Li-GAN
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
srun python3 -u train_flatcam_classifier.py "$@"
