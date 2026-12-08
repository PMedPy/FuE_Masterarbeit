#!/bin/bash
#SBATCH --job-name fue-shuf
#SBATCH --gpus 1
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH --time 1-00:00:00
#SBATCH --output slurm_logs/%x_%j.out
#SBATCH --error  slurm_logs/%x_%j.err

# ===========================================================================
# Der Shuffle-Score ueber den gesamten Sequenzpool.
#
#   cd ~/FuE_Masterarbeit && mkdir -p slurm_logs
#   JOB=$(sbatch --parsable wrath_of_god/scripts/19_eval_cache/cache_shuffle.slurm)
#   echo $JOB && tail -F slurm_logs/fue-shuf_${JOB}.out
#
# KANN GLEICHZEITIG MIT cache_cpu_nachlauf.slurm LAUFEN: anderer Scorer,
# anderer Fingerabdruck, andere Cache-Datei.
#
# WARUM DAS EIN EIGENER JOB IST
# ShuffleScorer rechnet je Sequenz n_perm + 1 Perplexitaeten, bei
# n_perm = 50 (Config) also 51. Ueber 207 740 Sequenzen sind das rund
# 10,6 Millionen ProGen2-Auswertungen -- eine eigene Groessenordnung
# gegenueber allem anderen im Panel.
#
# LAUFZEIT, hergeleitet statt geraten: in Job 6839 hat ProGen2 57 902
# Sequenzen in 4,6 min gerechnet, also 4,8 ms je Sequenz. Der volle Pool
# waere damit 16,5 min, mal 51 also rund 14 h. --time steht auf 24 h: das
# deckt auch ab, dass die Schaetzung um die Haelfte danebenliegt.
#
# Ein Abbruch am Zeitlimit waere kein Totalverlust. Der Evaluator schreibt
# den Cache alle 2000 Sequenzen; ein zweiter Lauf setzt dort auf.
#
# INNERER SCORER IST ProGen2, nicht ESM -- so macht es auch
# 13_eval_panel.py. Der Fingerabdruck lautet entsprechend
#   shuffle-progen2__hugohrban-progen2-medium-ppl_progen2-K50-s0
# und ist damit verschieden von den Vorversuchen mit K10 und K20.
#
# Die 401 brauchbaren Zeilen aus frueheren Versuchen liegen in
# data/cache/ statt in data/cache/scores/ und werden deshalb nicht
# gefunden, sondern neu gerechnet. Bei 401 von 207 740 ist das egal.
#
# Speicher: der Evaluator gibt Bloecke von 2000 Sequenzen, daraus macht
# ShuffleScorer 2000 * 51 = 102 000 Sequenzen je Aufruf. ProGen2 stueckelt
# die intern in Batches von 32, der Speicher bleibt also flach -- 64G ist
# Reserve, kein Bedarf.
# ===========================================================================

set -euo pipefail

PROJECT="$HOME/FuE_Masterarbeit"
cd "$PROJECT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fue-amp

export PYTHONPATH="$PROJECT/wrath_of_god/src"
export PYTHONUNBUFFERED=1
export TORCH_HOME="$HOME/.cache/torch"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg

mkdir -p "$PROJECT/wrath_of_god/tmp"

echo "=== Job $SLURM_JOB_ID auf $(hostname) ==="
date -Is
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

# KEIN srun: scheitert auf diesem Cluster mit "Task launch ... failed".
python wrath_of_god/scripts/19_eval_cache/19_fill_cache.py --scorer shuffle_progen2

echo "=== fertig ==="
date -Is
echo "Verbrauch:  sacct -j $SLURM_JOB_ID --format=JobID,MaxRSS,Elapsed,State"
