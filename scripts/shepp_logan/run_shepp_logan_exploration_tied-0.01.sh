#!/bin/bash
#SBATCH --job-name=bovip_shepplogan
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --error=logs/slurm_%A_%a.err
#SBATCH --array=0-999                 # 1 acquisition * 1 schedule * 1000 seeds
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --partition=cpu,cpu_il

source .venv/bin/activate
OUT=results/shepp-logan/shepp_logan_final
mkdir -p logs "${OUT}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"

ACQ="tight_biased_ucb"
SCHED="exploration_tied-0.01"
seed=${SLURM_ARRAY_TASK_ID}

echo "Task ${SLURM_ARRAY_TASK_ID}: acq=${ACQ} schedule=${SCHED} seed=${seed}"

python experiments/shepp_logan.py \
    --num_rays     100                         \
    --num_angles   100                         \
    --n_pixels     128                         \
    --prior_var    1500.0                      \
    --length_scale 2.0 2.0 1.0                 \
    --b_max        1000                        \
    --acq          "${ACQ}"                    \
    --schedule     "${SCHED}"                  \
    --seed         "${seed}"                   \
    --n_iterations 400                         \
    --n_samples    16                          \
    --n_jobs       16                          \
    --noise_floor  1e-3                        \
    --output_dir   "${OUT}"
