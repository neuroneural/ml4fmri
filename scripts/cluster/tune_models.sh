#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 24
#SBATCH --mem=128g
#SBATCH -p qTRDGPUH
#SBATCH -t 3-00:00:00
#SBATCH --exclude=arctrddgxa001
#SBATCH --gres=gpu:A100:1
#SBATCH -J tune_models
# one task per model in MODELS below; qTRDGPUH allows 8 GPUs per user, so 8 run at a time
#SBATCH --array=0-12
# -D . runs in the submit folder: submit from the repository root,
# `sbatch scripts/cluster/tune_models.sh` (mkdir -p scripts/cluster/logs first)
#SBATCH -D .
#SBATCH --output=scripts/cluster/logs/%x_%A_%a.out
#SBATCH -A psy53c17

# Before the first run, make the UKB tuning subset once; subjects.csv logs who is in it:
#   sbatch -p qTRD -A psy53c17 -c 2 --mem=48g -t 01:00:00 -D . -J ukb_subset \
#       -o scripts/cluster/logs/%x_%j.out --wrap \
#       "/data/users2/ppopov1/miniconda/envs/ml4fmri/bin/python scripts/cluster/ukb_tuning_subset.py"

set -e
echo "Running on host: $HOSTNAME" >&2
echo "Job ID: $SLURM_JOB_ID, task $SLURM_ARRAY_TASK_ID" >&2

export TMPDIR=/tmp
export PYTHONFAULTHANDLER=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MKL_THREADING_LAYER=GNU   # conda MKL vs torch's OpenMP

source /data/users2/ppopov1/miniconda/bin/activate ml4fmri   # an env with ml4fmri installed
echo "Using python from: $(which python)"

# this task's model; the fast ones first, as in MODEL_SETS["all"]
MODELS=(LR meanMLP MILC Transformer meanTransformer BNT BrainNetCNN LSTM meanLSTM FBNetGen DICE Glacier BolT)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
echo "Model: $MODEL" >&2

# --workers-per-gpu 2 if check_gpus.sh shows that two workers per GPU run faster;
# --set experiment.epochs=100 halves the time per fit
python scripts/cluster/tune_model.py \
    --data assets/tune/ukb_sexes/subset.npz \
    --model "$MODEL" \
    --trials 32 \
    --halving 3 \
    --workers-per-gpu 1

echo "Job $SLURM_JOB_ID completed"
