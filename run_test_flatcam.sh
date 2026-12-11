#!/bin/bash
#SBATCH --job-name=flatcam_test
#SBATCH --partition=gpu-a100,gpu-l40s,gpu-v100,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
source /scratch/p522p287/ENV/bin/activate
cd /home/p522p287/scratch/CODE/Li-GAN
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
RUN_DIR=${1:?Usage: sbatch run_test_flatcam.sh TRAINED_RUN_DIR [extra evaluator arguments]}
shift
srun python3 -u test_flatcam_trained.py --run-dir "$RUN_DIR" --output "results/flatcam_test/$(basename "$RUN_DIR")_${SLURM_JOB_ID}" --bs 4 "$@"
