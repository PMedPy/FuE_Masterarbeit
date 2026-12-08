#!/bin/bash
#SBATCH --job-name fue-tools
#SBATCH --cpus-per-task 4
#SBATCH --mem 16G
#SBATCH --time 0-01:00:00
#SBATCH --output slurm_logs/%x_%j.out
#SBATCH --error  slurm_logs/%x_%j.err

# ===========================================================================
# Rauchtest der vier Fremdtool-Scorer auf einem RECHENKNOTEN.
#
# AUS DER REPO-WURZEL abschicken, slurm_logs/ muss existieren:
#   cd ~/FuE_Masterarbeit && mkdir -p slurm_logs
#   JOB=$(sbatch --parsable wrath_of_god/scripts/test_tools.slurm)
#   echo $JOB && tail -F slurm_logs/fue-tools_${JOB}.out
#
# KEINE GPU und kein -w: keines der vier Werkzeuge rechnet auf der GPU
# (HemoPI2 importiert torch, CPU genuegt). Ohne --gpus und ohne festen
# Knoten startet der Job in der Regel sofort statt hinter den Trainings zu
# warten -- und ein Rauchtest, auf den man zwei Stunden wartet, wird nicht
# gemacht.
#
# WARUM ALS JOB UND NICHT AUF DEM LOGIN-KNOTEN
# Der Login-Knoten wuerde bei AMPlify ein falsches Gruen liefern. AMPlify
# laeuft per `srun --container-image=...` (Pyxis), und srun verhaelt sich an
# den beiden Orten verschieden:
#
#   * srun direkt vom Login-Knoten: laeuft.
#   * srun INNERHALB eines sbatch-Skripts: scheitert auf diesem Cluster mit
#     "Task launch ... failed: Communication connection failure"
#     (cluster_anleitung.md Abschnitt 7 und 9).
#
# Im Eval-Lauf steckt AMPlify genau im zweiten Fall. Dieser Job ist der
# einzige Ort, an dem sich das vorher messen laesst. Faellt AMPlify hier
# aus und die anderen drei laufen, ist die Ursache gefunden und nicht das
# Werkzeug schuld -- dann siehe "Weg B" unten.
#
# WEG B, falls Pyxis im Job scheitert
# `enroot start` ist kein Slurm-Task-Launch, sondern ein normaler
# Kindprozess, und umgeht das Problem damit. Enroot liegt auf diesem
# Cluster vor (scripts/build_container.sh benutzt es). Das braucht aber
# eine kleine Ergaenzung in external.py (_enroot_run neben
# _srun_container) und ein einmal importiertes .sqsh -- erst machen, wenn
# dieser Job gezeigt hat, dass es noetig ist.
#
# WEG C ist der Conda-Rueckfall (--amplify conda). Erwartung: der Solver
# scheitert, weil amp-amplify python=3.6 verlangt und conda-forge 3.6
# nicht mehr fuehrt. Mitgetestet, weil "erwartet" und "gemessen" zwei
# verschiedene Dinge sind.
# ===========================================================================

set -euo pipefail

PROJECT="$HOME/FuE_Masterarbeit"
cd "$PROJECT"

# Nicht-interaktive Shell liest ~/.bashrc nicht -- ohne das kein conda activate.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fue-amp

export PYTHONPATH="$PROJECT/wrath_of_god/src"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1          # HemoPI2 bringt seine Modelle mit: kein Netz noetig
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1   # sonst steht die Ausgabe minutenlang im Puffer statt im Log
export MPLBACKEND=Agg            # kein Display auf dem Rechenknoten

mkdir -p "$PROJECT/wrath_of_god/tmp"

echo "=== Job $SLURM_JOB_ID auf $(hostname) ==="
date -Is

# Die vier Umgebungen muessen existieren, sonst stirbt jeder Scorer einzeln
# an derselben Ursache und das Log ist viermal derselbe Traceback.
echo
echo "--- Conda-Umgebungen ---"
FEHLT=0
for ENV in amp-macrel amp-antibp3 amp-hemopi; do
    if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
        echo "ok      $ENV"
    else
        echo "FEHLT   $ENV   -> mamba env create -f environment-${ENV}.yml"
        FEHLT=1
    fi
done
# amp-amplify ist optional: normal laeuft der Container.
conda env list | awk '{print $1}' | grep -qx amp-amplify \
    && echo "ok      amp-amplify (Rueckfall)" \
    || echo "fehlt   amp-amplify (ok, solange der Container laeuft)"

if [ "$FEHLT" -ne 0 ]; then
    echo
    echo "FEHLER: mindestens eine Pflicht-Umgebung fehlt. Abbruch, bevor"
    echo "die Scorer dieselbe Meldung viermal erzeugen."
    exit 1
fi

echo
echo "--- Container-Werkzeuge (fuer AMPlify) ---"
command -v enroot >/dev/null && enroot version || echo "enroot: nicht im PATH"
scontrol show config 2>/dev/null | grep -i -E "plugstack|SwitchType" || true

echo
echo "--- Rauchtest ---"
# KEIN srun: scheitert auf diesem Cluster mit "Task launch ... failed".
# (Dass AMPlify intern selbst srun ruft, ist genau der Punkt dieses Tests.)
python wrath_of_god/scripts/17_test_tools.py --amplify beide

echo
echo "=== fertig ==="
date -Is
