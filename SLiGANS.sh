#!/bin/bash
#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres="gpu:titanxp:2"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH -J IMAGE_STEGANOGRAPHY
#SBATCH -o slurm-%j.out
python3 main.py