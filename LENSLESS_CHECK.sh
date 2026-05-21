#!/bin/bash
#SBATCH -c 1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH -J LQUALITY
#SBATCH -o slurm-%j.out

#SBATCH -p gpu
#SBATCH --gres="gpu:titanxp:1"
#python3 LenslessQualityCheck.py
#python3 LenslessGenerator.py
python3 make_celeba_lensless.py