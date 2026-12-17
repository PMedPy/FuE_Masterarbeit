#!/usr/bin/env bash
#SBATCH --job-name=train8M
#SBATCH -w bioinf-euryale.mni.thm.de
#SBATCH --gpus 1
#SBATCH --cpus-per-task 4
#SBATCH --mem 24G
#SBATCH --time 0-08:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
set -euo pipefail

PROJECT="${HOME}/FuE_Masterarbeit"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fue-amp

export PYTHONPATH="$PROJECT/wrath_of_god/src"
export TORCH_HOME="$PROJECT/.torch"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-${USER}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TQDM_MININTERVAL=60
mkdir -p "$MPLCONFIGDIR"

cd "$PROJECT/wrath_of_god"

RUN_NAME="${RUN_NAME:-aguirre-small}"
EPOCHS="${EPOCHS:-100}"

echo "Knoten : $(hostname)"
echo "Lauf   : $RUN_NAME mit $EPOCHS Epochen, ESM 8M"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"Start  : %H:%M:%S"

python scripts/06_train.py --name "$RUN_NAME" --esm 8M --epochs "$EPOCHS" --device cuda

date +"Ende   : %H:%M:%S"
