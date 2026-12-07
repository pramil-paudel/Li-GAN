#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH -J ligan_v3
#SBATCH -o slurm-%j.out
#SBATCH -p gpu-a100,gpu-v100,gpu-l40s,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --gres=gpu:1

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Partition: $SLURM_JOB_PARTITION"

nvidia-smi

# python3 main_128.py
# python3 test/generate_steganalysis_data.py
# python3 run_stego_v3.py
# python3 evaluate_v3.py

#python3 -u evaluate_psf_direct.py
#python3 -u evaluate_psf_v7_metrics.py
#python3 -u pilot_flatcam_hnet_rnet.py --calib ./flatcam_calibdata.mat
#python3 -u train_flatcam_v3.py --storage-bits 0
python3 -u train_flatcam_v3.py --storage-bits 8 --beta 1.0 --output training/flatcam_global_8bit_beta10