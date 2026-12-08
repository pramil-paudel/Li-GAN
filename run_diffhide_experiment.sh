#!/bin/bash
#SBATCH --job-name=diffhide_exp
#SBATCH --partition=gpu-a100,gpu-l40s,gpu-v100,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
source /scratch/p522p287/ENV/bin/activate
cd /home/p522p287/scratch/CODE/Li-GAN
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
experiment=${1:?Usage: sbatch run_diffhide_experiment.sh rgb
Other choices: full noest code4 code16 patch8 noae nomatch lightwrite}
shift
case "$experiment" in
    rgb|full|noest|code4|code16|patch8|noae|nomatch|lightwrite) ;;
    *) echo "Unknown experiment: $experiment" >&2; exit 2 ;;
esac
srun python3 -u run_diffhide_experiments.py "$experiment" "$@"
