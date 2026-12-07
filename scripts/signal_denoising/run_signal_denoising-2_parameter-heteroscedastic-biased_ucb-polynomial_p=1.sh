#!/bin/bash
#SBATCH --job-name=bovip
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --error=logs/slurm_%A_%a.err
#SBATCH --array=0-999                 # 1 acquisition * 1 schedule * 1000 seeds
#SBATCH --cpus-per-task=16            
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --partition=cpu,cpu_il               

source .venv/bin/activate
mkdir -p logs results/signal_denoising/2-parameter/tight-acq
export PYTHONPATH="$(pwd):${PYTHONPATH}"

ACQS=("tight_biased_ucb")
SCHEDULES=("polynomial_p=1_bmax=10")
N_ACQS=1
N_SCHEDULES=1
N_SEEDS=1000

task_id=${SLURM_ARRAY_TASK_ID}
seed=$((task_id % N_SEEDS));          task_id=$((task_id / N_SEEDS))
sched_idx=$((task_id % N_SCHEDULES)); task_id=$((task_id / N_SCHEDULES))
acq_idx=${task_id}

ACQ=${ACQS[$acq_idx]}
SCHED=${SCHEDULES[$sched_idx]}

echo "Task ${SLURM_ARRAY_TASK_ID}: acq=${ACQ} schedule=${SCHED} seed=${seed}"

python experiments/signal_denoising-2_parameter.py \
    --acq          "${ACQ}"                    \
    --schedule     "${SCHED}"                  \
    --seed         "${seed}"                   \
    --n_iterations 400                         \
    --n_samples    16                          \
    --n_jobs       16                          \
    --noise_floor   1e-3                          \
    --output_dir   results/signal_denoising/2-parameter/tight-acq