#!/bin/bash
#SBATCH -c 1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -J PROVABLE_TEST
#SBATCH -o slurm-%j.out
#SBATCH -p gpu
#SBATCH --gres="gpu:1"


#python3 make_celeba_lensless.py --device cuda
#python3 DiffHideTest.py --device cuda
#python3 DiffHideProvablyTest.py --device cuda
python3 main_128.py