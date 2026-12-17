#!/usr/bin/env bash
#SBATCH --job-name=embed8M
#SBATCH -w bioinf-euryale.mni.thm.de
#SBATCH --gpus 1
#SBATCH --cpus-per-task 4
#SBATCH --mem 16G
#SBATCH --time 0-01:00:00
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
export TQDM_MININTERVAL=30
mkdir -p "$MPLCONFIGDIR"

cd "$PROJECT/wrath_of_god"
echo "Knoten : $(hostname)"
python -c "import torch; print('Device :', 'cuda' if torch.cuda.is_available() else 'CPU -- ABBRECHEN')"

python scripts/05_build_embeddings.py

echo "--- Ergebnis ---"
ls -lh data/cache/ | grep -i '8M'
