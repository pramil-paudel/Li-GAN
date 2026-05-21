#!/bin/bash
#SBATCH -c 1
#SBATCH --mem=212G
#SBATCH --time=48:00:00
#SBATCH -J IMAGENET
#SBATCH -o slurm-%j.out
#SBATCH -p gpu
#SBATCH --gres="gpu:1"

#python3 DiffHideTest.py --device cuda
python3 main_128.py