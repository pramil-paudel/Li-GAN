#!/bin/bash
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -J test_job
#SBATCH -o slurm-%j.out

#SBATCH -p gpu
#SBATCH --gres="gpu:titanxp:1"
python3 main_128.py