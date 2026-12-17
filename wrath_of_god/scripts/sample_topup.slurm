#!/usr/bin/env bash
#SBATCH --job-name=topup
#SBATCH -w bioinf-euryale.mni.thm.de
#SBATCH --gpus 1
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --time 0-04:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

# Nachzug-Sampling, um die 50k-Saetze auf 50 000 VERSCHIEDENE Sequenzen
# aufzufuellen. Reines Sampeln, keine Scorer, keine Eval.
#
# Aufbau wie sample.slurm / sample_8M.slurm: MODELL waehlt Skript, Laufordner
# und Batchgroesse, damit nicht zwei fast gleiche Jobdateien entstehen.
#
# Abschicken (aus ~/FuE_Masterarbeit, slurm_logs muss existieren):
#
#   # Big (650M): 1177 fehlen, P(Kollision) 3,1 % -> ~1215 noetig, 2500 mit Reserve
#   #            bei ~3600 Seq/h sind das etwa 45 min
#   sbatch --export=ALL,MODELL=big,N=2500,SEED=90000 \
#          wrath_of_god/scripts/sample_topup.slurm
#
#   # Small (8M): 25 fehlen -> 200 reicht mit grosser Reserve, wenige Minuten
#   sbatch -w bioinf-yamata.mni.thm.de --mem 12G \
#          --export=ALL,MODELL=small,N=200,SEED=90000 \
#          wrath_of_god/scripts/sample_topup.slurm
#
#   squeue -u $USER
#
# SEED ist Pflicht und der einzige kritische Parameter.
# 08/09_sample.py geben Block b den Seed SEED+b, und sample_embeddings()
# setzt damit den globalen torch-RNG. Beide 50k-Laeufe liefen mit SEED=666
# und CHUNK=1000, also 50 Bloecke -> die Seeds 666..715 sind verbraucht.
# Ein Nachzug in diesem Bereich erzeugt dasselbe Rauschen und damit
# teilweise dieselben Sequenzen; die fliegen bei 13_dedup_topup.py wieder
# raus, haben aber GPU-Zeit gekostet. 90000 liegt sicher daneben.
# Der Job gibt unten aus, welche Seeds er verbraucht.

set -euo pipefail

PROJECT="${HOME}/FuE_Masterarbeit"

MODELL="${MODELL:?MODELL muss gesetzt sein: big oder small}"
SEED="${SEED:?SEED muss gesetzt sein -- und darf nicht in 666..715 liegen}"

case "$MODELL" in
  big)
    SKRIPT="scripts/08_sample.py"
    RUN="${RUN:-runs/train_cluster650_2026-11-04_1615}"
    N="${N:-2500}"
    BS="${BS:-256}"
    NAME="ampdiffusion_650M"
    ;;
  small)
    SKRIPT="scripts/09_sample_8M.py"
    RUN="${RUN:-runs/train_aguirre-small_2026-11-15_1454}"
    N="${N:-200}"
    BS="${BS:-512}"
    NAME="aguirre-small"
    ;;
  *)
    echo "FEHLER: MODELL='$MODELL' -- erlaubt sind big und small"; exit 1 ;;
esac

TAG="${TAG:-final}"
CHUNK="${CHUNK:-1000}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fue-amp

export PYTHONPATH="$PROJECT/wrath_of_god/src"
export TORCH_HOME="$PROJECT/.torch"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-${USER}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$MPLCONFIGDIR"

cd "$PROJECT/wrath_of_god"

OUT="${OUT:-$RUN/samples/topup_${NAME}_s${SEED}_n${N}}"

echo "Knoten : $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"Start  : %H:%M:%S"

# Eingaben pruefen, bevor ein 6-GB-Checkpoint von NFS gelesen wird.
[ -d "$RUN" ] || { echo "FEHLER: Lauf-Ordner $RUN fehlt"; exit 1; }
CKPT="$RUN/${TAG}.pt"
[ -f "$CKPT" ] || CKPT="$RUN/checkpoints/checkpoint_${TAG}.pt"
[ -f "$CKPT" ] || { echo "FEHLER: kein Checkpoint fuer tag='$TAG' in $RUN"; exit 1; }

BLOECKE=$(( (N + CHUNK - 1) / CHUNK ))
echo "Modell : $MODELL   ($SKRIPT)"
echo "Lauf   : $RUN"
echo "Ckpt   : $CKPT"
echo "Plan   : N=$N, batch=$BS, chunk=$CHUNK, tag=$TAG"
echo "Seeds  : dieser Job verbraucht ${SEED}..$(( SEED + BLOECKE - 1 ))  (${BLOECKE} Bloecke)"
echo "         verbraucht vom 50k-Lauf: 666..715 -- darf sich nicht ueberschneiden"
echo "Ausgabe: ${OUT}.faa / ${OUT}.csv"
echo

python "$SKRIPT" \
    --run "$RUN" \
    --tag "$TAG" \
    -n "$N" \
    --batch-size "$BS" \
    --chunk "$CHUNK" \
    --length-source train \
    --seed "$SEED" \
    --out "$OUT" \
    --device cuda

date +"Ende   : %H:%M:%S"
echo
echo "Zeilen im Nachzug      : $(( $(wc -l < "${OUT}.csv") - 1 ))"
echo "davon verschieden      : $(tail -n +2 "${OUT}.csv" | cut -d, -f3 | sort -u | wc -l)"
echo "Holen (PowerShell):"
echo "  pull-thm \"wrath_of_god/${OUT}.csv\" \"\$LOCAL\\wrath_of_god\\results\\50k_samples\""
