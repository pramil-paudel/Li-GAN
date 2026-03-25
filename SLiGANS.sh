#!/bin/bash
#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres="gpu:v100:1"
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH -J IMAGE_STEGANOGRAPHY
#SBATCH -o slurm-%j.out
python3 main.py