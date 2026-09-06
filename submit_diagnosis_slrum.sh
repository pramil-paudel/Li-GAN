#!/bin/bash
#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres="gpu:p100:1"
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH -J diagnosis
#SBATCH -o slurm-%j.out
#python3 diagnose_quantization.py
python3 test/generate_steganalysis_data.py