#!/bin/bash
#SBATCH --job-name fue-bench
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH --time 0-06:00:00
#SBATCH --output slurm_logs/%x_%j.out
#SBATCH --error  slurm_logs/%x_%j.err

# ===========================================================================
# Durchsatz der vier Fremdtool-Scorer an einem Chunk von 5000 Sequenzen.
#
# AUS DER REPO-WURZEL abschicken, slurm_logs/ muss existieren:
#   cd ~/FuE_Masterarbeit && mkdir -p slurm_logs
#   JOB=$(sbatch --parsable wrath_of_god/scripts/bench_tools.slurm)
#   echo $JOB && tail -F slurm_logs/fue-bench_${JOB}.out
#
# Voraussetzung: Job 6833 (scripts/test_tools.slurm) ist gruen. Dieses
# Skript prueft nichts mehr, es misst nur -- scheitert ein Werkzeug hier,
# ist seit dem Rauchtest etwas an der Umgebung passiert.
#
# --time 0-06:00:00 ist absichtlich grosszuegig: wie lange der Lauf
# dauert, ist genau die Frage, die er beantwortet. Zwei Aufrufe je
# Werkzeug, 5050 Sequenzen insgesamt. AMPlify ist der Kandidat fuer die
# Ueberraschung (TensorFlow 1.10 auf der CPU).
#
# 8 Kerne, weil Macrel intern parallelisiert; die anderen drei sind
# weitgehend einkernig. --mem 32G ist Reserve: HemoPI2 laedt beim Import
# ein ESM-Modell, und AMPlify haelt sein Keras-Modell im RAM. Der echte
# Bedarf steht nach dem Lauf in
#   sacct -j <JOB> --format=JobID,MaxRSS,Elapsed,State
# und gehoert in die SBATCH-Zeilen des Eval-Jobs.
#
# KEINE GPU: keines der vier rechnet darauf, und ohne GPU-Anforderung
# startet der Job sofort.
# ===========================================================================

set -euo pipefail

PROJECT="$HOME/FuE_Masterarbeit"
cd "$PROJECT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fue-amp

export PYTHONPATH="$PROJECT/wrath_of_god/src"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1   # sonst steht die Ausgabe minutenlang im Puffer statt im Log
export MPLBACKEND=Agg            # kein Display auf dem Rechenknoten

mkdir -p "$PROJECT/wrath_of_god/tmp"

echo "=== Job $SLURM_JOB_ID auf $(hostname) ==="
date -Is
echo "Kerne: ${SLURM_CPUS_PER_TASK:-?} | RAM: ${SLURM_MEM_PER_NODE:-?} MB"

# KEIN srun: scheitert auf diesem Cluster mit "Task launch ... failed".
# Werkzeugauswahl von aussen setzbar, damit eine Nachmessung keine
# Dateiaenderung braucht:
#   sbatch --export=ALL,TOOLS=antibp3 wrath_of_god/scripts/bench_tools.slurm
TOOLS="${TOOLS:-macrel amplify antibp3 hemopi}"
echo "Werkzeuge: $TOOLS"

python wrath_of_god/scripts/18_bench_tools.py \
    --fasta wrath_of_god/data_tracked/eval_sets/panel_ania_input_aguirre_big.fasta \
    --n 5000 --n-klein 50 --tools $TOOLS

echo
echo "=== fertig ==="
date -Is
echo "RAM-Bedarf nachsehen:  sacct -j $SLURM_JOB_ID --format=JobID,MaxRSS,Elapsed,State"
