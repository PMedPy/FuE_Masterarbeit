#!/usr/bin/env bash
#SBATCH --job-name=sample8M
#SBATCH -w bioinf-euryale.mni.thm.de
#SBATCH --gpus 1
#SBATCH --cpus-per-task 4
#SBATCH --mem 24G
#SBATCH --time 0-24:00:00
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
mkdir -p "$MPLCONFIGDIR"

cd "$PROJECT/wrath_of_god"

RUN="${RUN:?RUN muss gesetzt sein}"
TAG="${TAG:-final}"
N="${N:-1024}"
BS="${BS:-512}"
CHUNK="${CHUNK:-1000}"
SEED="${SEED:-666}"
OUT="${OUT:-}"

ARGS=(--run "$RUN" --tag "$TAG" -n "$N" --batch-size "$BS"
      --chunk "$CHUNK" --seed "$SEED" --device cuda)
[ -n "$OUT" ] && ARGS+=(--out "$OUT")

echo "Knoten : $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"Start  : %H:%M:%S"
echo "Args   : ${ARGS[*]}"

python scripts/09_sample_8M.py "${ARGS[@]}"

date +"Ende   : %H:%M:%S"
