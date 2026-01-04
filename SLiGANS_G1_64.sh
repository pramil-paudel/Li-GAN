#!/bin/bash
#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres="gpu:p100:1"
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH -J IMAGE_STEGANOGRAPHY
#SBATCH -o slurm-%j.out
python3 main_testing.py