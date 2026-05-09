#!/bin/bash
#SBATCH -c 1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH -J test_job
#SBATCH -o slurm-%j.out

#SBATCH -p gpu
#SBATCH --gres="gpu:v100:1"
python3 LenslessQualityCheck.py