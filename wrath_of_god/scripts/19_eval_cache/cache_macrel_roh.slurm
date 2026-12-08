#!/bin/bash
#SBATCH --job-name fue-mroh
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH --time 0-02:00:00
#SBATCH --output slurm_logs/%x_%j.out
#SBATCH --error  slurm_logs/%x_%j.err

# ===========================================================================
# MacrelRohScorer ueber den gesamten Sequenzpool -- Lauf A, "wie erzeugt".
#
#   cd ~/FuE_Masterarbeit && mkdir -p slurm_logs
#   JOB=$(sbatch --parsable wrath_of_god/scripts/19_eval_cache/cache_macrel_roh.slurm)
#   echo $JOB && tail -F slurm_logs/fue-mroh_${JOB}.out
#
# WARUM DAS NOETIG IST
# Macrel entfernt ein fuehrendes Methionin, bevor es bewertet. AMPlify und
# AntiBP3 tun das nicht. Bei einer Sequenz, die mit M anfaengt, urteilt
# Macrel also ueber eine ANDERE Sequenz als die beiden anderen Werkzeuge,
# und der Konsens aus drei Stimmen ist ein Konsens ueber drei verschiedene
# Eingaben.
#
# Gezaehlt am 2026-12-06, Anteil der Sequenzen mit fuehrendem M:
#
#     test_amps (Decke)   11,2 %
#     shuffled             1,3 %
#     uniprot              2,1 %
#     random_len           4,8 %
#     torres              80,7 %
#     aguirre_small       87,0 %
#     aguirre_big         69,4 %
#
# Der Fehler trifft also genau die Gruppen asymmetrisch, die verglichen
# werden sollen: bei den generierten Saetzen fast immer, bei der Decke
# selten. Eine Vote-Rate der Generierten gegen die der Decke ist damit
# verzerrt, und zwar systematisch.
#
# MacrelRohScorer stellt jeder Sequenz EIN M voran. Macrel entfernt genau
# eines, bewertet also exakt das Original -- gleichgueltig, ob es mit M
# beginnt. Eigene Spalten (p_macrel_roh, p_hemo_macrel_roh), eigener
# Fingerabdruck, eigene Cache-Datei. Der bestehende macrel-Cache bleibt
# unberuehrt; T8 in report.py vergleicht danach beide Laeufe.
#
# LAUFZEIT: Macrel schafft rund 1719 Sequenzen je Sekunde (Job 6836), die
# 207 724 bewertbaren also in etwa zwei Minuten plus Prozessstarts.
# --time 2 h ist grosszuegig und kostet nichts, weil der Job vorher endet.
#
# 8 Kerne, nicht 2: siehe die Begruendung in cache_cpu.slurm.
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
echo "Kerne: ${SLURM_CPUS_PER_TASK:-?}"
date -Is

# KEIN srun: scheitert auf diesem Cluster mit "Task launch ... failed".
python wrath_of_god/scripts/19_eval_cache/19_fill_cache.py --scorer macrel_roh

echo "=== fertig ==="
date -Is
echo "Verbrauch:  sacct -j $SLURM_JOB_ID --format=JobID,MaxRSS,Elapsed,State"
