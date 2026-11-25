#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem=256g
#SBATCH -p qTRDGPUH
#SBATCH -t 03:00:00
#SBATCH --exclude=arctrddgxa001
#SBATCH --gres=gpu:A100:2
#SBATCH -J check_gpus
# -D . runs in the submit folder: submit from the repository root,
# `sbatch scripts/cluster/check_gpus.sh` (mkdir -p scripts/cluster/logs first)
#SBATCH -D .
#SBATCH --output=scripts/cluster/logs/%x_%j.out
#SBATCH -A psy53c17

set -e
echo "Running on host: $HOSTNAME" >&2
echo "Job ID: $SLURM_JOB_ID" >&2

export TMPDIR=/tmp
export PYTHONFAULTHANDLER=1
export MKL_THREADING_LAYER=GNU   # conda MKL vs torch's OpenMP

source /data/users2/ppopov1/miniconda/bin/activate ml4fmri   # an env with ml4fmri installed
echo "Using python from: $(which python)"

# the GPUs' compute mode: Default lets processes share a GPU, Exclusive_Process doesn't
nvidia-smi --query-gpu=index,name,compute_mode,memory.total --format=csv

# run_jobs: where workers run, two on one GPU, and speed per layout of workers
python scripts/cluster/check_run_jobs.py

# DDP: one fit split across all the job's GPUs, and a resumed fit
accelerate launch --multi_gpu --num_machines 1 --num_processes "$SLURM_GPUS_ON_NODE" \
    --mixed_precision no --dynamo_backend no scripts/cluster/check_ddp.py

echo "Job $SLURM_JOB_ID completed"
