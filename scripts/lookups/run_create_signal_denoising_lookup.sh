#!/bin/bash
#SBATCH --job-name=bovip
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --error=logs/slurm_%A_%a.err
#SBATCH --cpus-per-task=64           
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --partition=cpu,cpu_il   

source .venv/bin/activate
export PYTHONPATH="$(pwd):${PYTHONPATH}"

python -u src/utils/create_signal_denoising_lookup.py