#!/bin/bash
#SBATCH --job-name fue-cpu
#SBATCH --array=0-3
#SBATCH --cpus-per-task 8
#SBATCH --mem 16G
#SBATCH --time 0-16:00:00
#SBATCH --output slurm_logs/%x_%A_%a.out
#SBATCH --error  slurm_logs/%x_%A_%a.err

# ===========================================================================
# Die vier Fremdwerkzeuge ueber den gesamten Sequenzpool, als Job-Array:
# ein Task je Werkzeug, alle vier gleichzeitig.
#
#   cd ~/FuE_Masterarbeit && mkdir -p slurm_logs
#   JOB=$(sbatch --parsable wrath_of_god/scripts/19_eval_cache/cache_cpu.slurm)
#   echo $JOB && squeue -u $USER
#
# WARUM EIN ARRAY UND NICHT EIN JOB
# Gemessen in Job 6836: AMPlify 142,7 ms und HemoPI2 139,8 ms je Sequenz,
# beide einkernig. Seriell waeren das ueber 25 h, parallel ist die Wandzeit
# die des langsamsten Werkzeugs, also gut 8 h. Faellt eines aus, laufen die
# anderen drei weiter.
#
# DASS DAS ERLAUBT IST, HAENGT AN EINER EIGENSCHAFT DES CACHES
# Der Evaluator legt eine Datei je `scorer.fingerprint` an. Vier
# verschiedene Werkzeuge = vier verschiedene Dateien, also kein Konflikt.
# Zwei Prozesse auf DEMSELBEN Scorer waeren dagegen ein Datenverlust (der
# Docstring des Evaluators sagt das ausdruecklich): der atomare Write
# schuetzt vor einer kaputten Datei, nicht vor verlorenen Zeilen.
# Deshalb hier genau ein Task je Werkzeug -- diese Datei NICHT auf
# Teilmengen desselben Werkzeugs umbauen.
#
# KEINE GPU: keines der vier rechnet darauf. Ohne GPU-Anforderung starten
# die Tasks sofort und blockieren niemandem eine Karte.
#
# 8 Kerne je Task. Vorher standen hier 2, mit der Begruendung, die
# Werkzeuge seien einkernig -- das war falsch und hat Job 6838_1 das
# Zeitlimit gekostet. AMPlify ist TensorFlow und nutzt Threads: mit
# OMP_NUM_THREADS=2 statt 8 lag es bei 514 ms je Sequenz statt der im
# Benchmark (der mit 8 Kernen lief) gemessenen 142,7 ms.
#
# --time 16 h ist rund doppelt so viel wie die Messung erwarten laesst.
# Der Puffer ist Absicht: gemessen wurde auf Euryale mit 3,6 GHz, und auf
# einem Knoten mit 2,2 GHz dauert einkerniger Code entsprechend laenger.
# ===========================================================================

set -euo pipefail

WERKZEUGE=(macrel amplify antibp3 hemopi)
TOOL="${WERKZEUGE[$SLURM_ARRAY_TASK_ID]}"

PROJECT="$HOME/FuE_Masterarbeit"
cd "$PROJECT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fue-amp

export PYTHONPATH="$PROJECT/wrath_of_god/src"
export PYTHONUNBUFFERED=1
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MPLBACKEND=Agg

mkdir -p "$PROJECT/wrath_of_god/tmp"

echo "=== Array-Task $SLURM_ARRAY_TASK_ID: $TOOL ==="
echo "Job $SLURM_ARRAY_JOB_ID auf $(hostname)"
date -Is

# KEIN srun: scheitert auf diesem Cluster mit "Task launch ... failed".
python wrath_of_god/scripts/19_eval_cache/19_fill_cache.py --scorer "$TOOL"

echo "=== $TOOL fertig ==="
date -Is
echo "Verbrauch:  sacct -j ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} --format=JobID,MaxRSS,Elapsed,State"
