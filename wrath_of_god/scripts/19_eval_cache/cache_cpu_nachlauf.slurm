#!/bin/bash
#SBATCH --job-name fue-nach
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH --time 0-12:00:00
#SBATCH --output slurm_logs/%x_%j.out
#SBATCH --error  slurm_logs/%x_%j.err

# ===========================================================================
# Nachlauf fuer die zwei Werkzeuge, die in Job 6838 nicht fertig wurden.
#
#   cd ~/FuE_Masterarbeit && mkdir -p slurm_logs
#   JOB=$(sbatch --parsable wrath_of_god/scripts/19_eval_cache/cache_cpu_nachlauf.slurm)
#   echo $JOB && tail -F slurm_logs/fue-nach_${JOB}.out
#
# WAS SCHIEFGING UND WAS SICH GEAENDERT HAT
#
# macrel (6838_0): abgestuerzt nach 10 000 von 207 740. Macrel entfernt das
#   N-terminale Methionin, aus der Sequenz "M" wird dabei der leere String,
#   und macrel_features.py greift danach auf dessen letztes Zeichen zu ->
#   IndexError, Exitcode 1, ganzer Block tot. Behoben durch min_len = 2 am
#   MacrelScorer: der Einzelrest wird jetzt als NaN ausgesortiert, bevor das
#   Tool ihn sieht. Zu rechnen sind noch ~197 740, bei 1719 Seq/s also
#   wenige Minuten.
#
# amplify (6838_1): Zeitlimit nach 111 984 von 207 740. Ursache war nicht
#   das Werkzeug, sondern dieses Skript: das Array lief mit 2 Kernen, der
#   Benchmark mit 8. AMPlify ist TensorFlow und nutzt Threads -- 514 ms je
#   Sequenz statt 142,7. Deshalb hier 8 Kerne. Dazu kommt ein Faktor 1,33
#   aus dem Padding auf die Blockmaximallaenge (der Pool geht bis 190
#   Residuen, der Benchmarksatz nur bis 50), also erwartet rund 190 ms je
#   Sequenz: ~95 756 offene Sequenzen in gut 5 h.
#
# Nichts von der bisherigen Arbeit ist verloren: der Evaluator schreibt den
# Cache alle 2000 Sequenzen, und gerechnet wird nur, was dort fehlt.
#
# EIN JOB, NICHT ZWEI: macrel braucht Minuten, das lohnt kein eigener Task.
# Scheitert macrel erneut, laeuft amplify trotzdem -- 19_fill_cache.py
# faengt je Scorer ab und macht mit dem naechsten weiter.
#
# --time 12 h ist rund das Doppelte der Erwartung.
# ===========================================================================

set -euo pipefail

PROJECT="$HOME/FuE_Masterarbeit"
cd "$PROJECT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fue-amp

export PYTHONPATH="$PROJECT/wrath_of_god/src"
export PYTHONUNBUFFERED=1
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg

mkdir -p "$PROJECT/wrath_of_god/tmp"

echo "=== Job $SLURM_JOB_ID auf $(hostname) ==="
echo "Kerne: ${SLURM_CPUS_PER_TASK:-?} | OMP_NUM_THREADS=$OMP_NUM_THREADS"
date -Is

# KEIN srun: scheitert auf diesem Cluster mit "Task launch ... failed".
python wrath_of_god/scripts/19_eval_cache/19_fill_cache.py --scorer macrel amplify

echo "=== fertig ==="
date -Is
echo "Verbrauch:  sacct -j $SLURM_JOB_ID --format=JobID,MaxRSS,Elapsed,State"
