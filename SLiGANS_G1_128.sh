#!/bin/bash
#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres="gpu:titanxp:1"
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH -J LIGANS_128
#SBATCH -o slurm-%j.out
python3 main_128.py
#python3 StegEval.py
#python3 StegoImageTest.py
#python3 PSF_as_key.py
#python3 StegoNewTest.py