#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH -J trpsteg_v2
#SBATCH -o slurm-%j.out
#SBATCH -p gpu-a100,gpu-v100,gpu-l40s,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --gres=gpu:1

set -e

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Partition: $SLURM_JOB_PARTITION"

cd /home/p522p287/scratch/CODE/Li-GAN

export OMP_NUM_THREADS=4
export MPLBACKEND=Agg

nvidia-smi

python3 -u run_stego_v3.py \
    --variant trpsteg_v2 \
    --epochs 200 \
    --bs 4 \
    --lr 0.0001 \
    --beta 0.7 \
    --workers 4