#!/bin/bash
#SBATCH --job-name fue-gpu
#SBATCH --gpus 1
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH --time 0-12:00:00
#SBATCH --output slurm_logs/%x_%j.out
#SBATCH --error  slurm_logs/%x_%j.err

# ===========================================================================
# Die Scorer, die eine GPU brauchen oder ohnehin billig sind, ueber den
# gesamten Sequenzpool. Laeuft gleichzeitig mit cache_cpu.slurm -- andere
# Scorer, andere Cache-Dateien, kein Konflikt.
#
#   cd ~/FuE_Masterarbeit && mkdir -p slurm_logs
#   JOB=$(sbatch --parsable wrath_of_god/scripts/19_eval_cache/cache_gpu.slurm)
#   echo $JOB && tail -F slurm_logs/fue-gpu_${JOB}.out
#
# EINE GPU, NICHT MEHR. Der Code kennt kein DataParallel, kein DDP und kein
# device_map: ein Prozess, ein cuda:0. Eine zweite Karte wuerde nur
# danebenstehen und waere fuer den Fachbereich gesperrt.
#
# Der Grossteil liegt schon im Cache (Stand 15.11.) -- was wirklich neu
# gerechnet wird, sagt vorher:
#   python wrath_of_god/scripts/19_eval_cache/19_fill_cache.py --bestand
#
# ACHTUNG esm2_pppl: der Fingerabdruck traegt den Modellnamen. Im Cache
# liegt esm2_t6_8M_UR50D, gerechnet wird mit esm2_t30_150M_UR50D -- dieser
# Scorer faengt also bei null an. Das ist der teuerste Posten dieses Jobs.
#
# ident_bekannt braucht mmseqs im PATH (siehe cluster_preflight_eval.md
# Abschnitt 2), deshalb die Pruefung unten.
#
# NICHT ENTHALTEN: shuffle_esm2. Der Shuffle-Scorer rechnet je Sequenz
# n_perm + 1 Perplexitaeten, bei n_perm = 50 also das Einundfuenfzigfache
# von esm2_pppl. Das ist eine eigene Groessenordnung und gehoert erst
# gemessen, dann eingeplant -- nicht nebenbei in diesen Job.
# ===========================================================================

set -euo pipefail

SCORER="apex progen2 esm2_pppl aa_entropy ident_bekannt"

PROJECT="$HOME/FuE_Masterarbeit"
cd "$PROJECT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fue-amp

export PYTHONPATH="$PROJECT/wrath_of_god/src"
export PYTHONUNBUFFERED=1
export TORCH_HOME="$HOME/.cache/torch"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1          # scheitert sofort statt nach Minuten im Timeout
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg

mkdir -p "$PROJECT/wrath_of_god/tmp"

echo "=== Job $SLURM_JOB_ID auf $(hostname) ==="
date -Is
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

command -v mmseqs >/dev/null || { echo "FEHLER: mmseqs nicht im PATH (ident_bekannt braucht es)"; exit 1; }
mmseqs version

# KEIN srun: scheitert auf diesem Cluster mit "Task launch ... failed".
python wrath_of_god/scripts/19_eval_cache/19_fill_cache.py --scorer $SCORER

echo "=== fertig ==="
date -Is
echo "Verbrauch:  sacct -j $SLURM_JOB_ID --format=JobID,MaxRSS,Elapsed,State"
