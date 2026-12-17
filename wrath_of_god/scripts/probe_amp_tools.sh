#!/bin/bash
# ===========================================================================
# probe_amp_tools.sh -- AMPlify und Macrel einmal gegen zehn Sequenzen.
#
# Zweck: die Ausgabeformate FESTSTELLEN, bevor die Scorer dagegen geschrieben
# werden. Dateinamen und Spaltenkoepfe sind bei beiden Tools nicht
# dokumentiert, und bei Macrel hat sich gezeigt, dass die Standardausgabe
# Nicht-AMPs komplett weglaesst.
#
# AUF DEM LOGIN-KNOTEN laufen lassen, NICHT per sbatch: das Anlegen der
# Umgebungen braucht Internet, und der Rechenknoten hat keins (siehe
# notizen/cluster_anleitung.md). Zehn Sequenzen brauchen Sekunden, keine GPU.
#
#   scp wrath_of_god/scripts/probe_amp_tools.sh thm:~/
#   ssh thm
#   bash ~/probe_amp_tools.sh
#
# Das Skript ist absichtlich SELBSTVERSORGEND: es legt die Test-FASTA und,
# falls sie im Projekt fehlen, auch die beiden Umgebungsdateien selbst an.
# Es genuegt also diese eine Datei auf dem Cluster.
#
# Am Ende steht ein Pfad auf dem Bildschirm -- diese eine Datei zurueckgeben.
#
# Mehrfach startbar: vorhandene Umgebungen werden nicht neu gebaut.
# ===========================================================================

# Bewusst KEIN -e: ein fehlgeschlagener Toolaufruf ist hier das Ergebnis und
# darf das Skript nicht beenden. Gerade "AMPlify --version gibt es nicht"
# ist eine Information, die gebraucht wird.
set -uo pipefail

PROJECT="${PROJECT:-$HOME/FuE_Masterarbeit}"
ARBEIT="$(mktemp -d)"
ZEIT="$(date +%Y-%m-%d_%H%M)"
BERICHT="$HOME/probe_amp_tools_${ZEIT}.txt"

exec > >(tee "$BERICHT") 2>&1

abschnitt() { echo; echo "================ $* ================"; }
versuch()  { echo; echo "\$ $*"; "$@"; echo "[exit $?]"; }

abschnitt "0. Umgebung"
date -Is
echo "hostname : $(hostname)"
echo "PROJECT  : $PROJECT"
echo "arbeit   : $ARBEIT"
command -v conda >/dev/null && conda --version || echo "conda FEHLT"
command -v mamba >/dev/null && mamba --version | head -1 || echo "mamba nicht da (conda wird benutzt)"

# conda in einer nicht-interaktiven Shell verfuegbar machen
if command -v conda >/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    echo "ABBRUCH: conda nicht im PATH. Erst Miniforge einrichten."
    exit 1
fi

# --- Umgebungsdateien -------------------------------------------------------
# Aus dem Projekt nehmen, wenn vorhanden, sonst hier erzeugen.
hole_yml() {
    local name="$1"
    local im_projekt="$PROJECT/environment-${name}.yml"
    if [[ -f "$im_projekt" ]]; then
        echo "$im_projekt"
        return
    fi
    local eigen="$ARBEIT/environment-${name}.yml"
    case "$name" in
      amp-amplify)
        cat > "$eigen" <<'YML'
name: amp-amplify
channels:
  - conda-forge
  - bioconda
dependencies:
  - python=3.6
  - amplify
YML
        ;;
      amp-macrel)
        cat > "$eigen" <<'YML'
name: amp-macrel
channels:
  - conda-forge
  - bioconda
dependencies:
  - python=3.11
  - macrel=1.6.1
YML
        ;;
    esac
    echo "$eigen"
}

erzeuge_env() {
    local name="$1"
    local datei
    datei="$(hole_yml "$name")"
    echo
    echo "--- Umgebung $name (aus $datei) ---"
    if conda env list | awk '{print $1}' | grep -qx "$name"; then
        echo "existiert schon, wird nicht neu gebaut."
        return 0
    fi
    local werkzeug="conda"
    command -v mamba >/dev/null && werkzeug="mamba"
    echo "\$ $werkzeug env create -f $datei"
    "$werkzeug" env create -f "$datei" 2>&1 | tail -25
    echo "[exit ${PIPESTATUS[0]}]"
}

# --- Test-FASTA -------------------------------------------------------------
# Zehn Sequenzen aus unseren eigenen Saetzen, Header im Format von
# data.write_fasta(). Zweck je Sequenz:
#   AMP_0/1  echtes AMP, kurz und mittel
#   AMP_2    echtes AMP mit 121 Residuen  -> Laengengrenze?
#   AMP_3    Aguirre Small, generiert
#   AMP_4    Aguirre Big, generiert       -> beginnt mit M
#   AMP_5    Torres, generiert            -> beginnt mit M
#   AMP_6/7  UniProt-Boden, kein AMP
#   AMP_8    Laenge 3                     -> Mindestlaenge?
#   AMP_9    enthaelt X                   -> NA-Zeile oder weggelassen?
FASTA="$ARBEIT/macrel_probe.faa"
cat > "$FASTA" <<'FAEOF'
>AMP_0
AAAALSRAALRAAVA
>AMP_1
ACNGLRPRFIRSICEKLVRKYQDK
>AMP_2
ATISSPDAVAAAAYTPYFEIYYGPNCASASRVYTGVNRGEAWINDTFNNTETGTAGYGQKIRNNAASIRTWNVQSVNIKGNDGTYIAFSSQGACVPLDSRFGNRRNNNIGWQTVPLGGFSN
>AMP_3
RKLAIVEAMALRRGSGEGVSKSEKQHLKLG
>AMP_4
MRVAVIGRRDIRTLRHH
>AMP_5
MKWLKIALRGLRMKL
>AMP_6
LDIHYHNFRDYA
>AMP_7
ENSIIATLAEYGIEAAADPKRPGVYVGERKIASLGLRIKNGSVYH
>AMP_8
GAL
>AMP_9
AAAXAAAAAXAAWAAXAAA
FAEOF
abschnitt "0b. Test-FASTA"
echo "Pfad: $FASTA"
grep -c "^>" "$FASTA" | xargs echo "Sequenzen:"
cat "$FASTA"

alles_zeigen() {
    local ordner="$1"
    echo
    echo "--- ls -l $ordner ---"
    ls -l "$ordner" 2>&1
    echo
    for f in "$ordner"/*; do
        [[ -f "$f" ]] || continue
        echo "--- INHALT: $(basename "$f") ---"
        case "$f" in
            *.gz) zcat "$f" 2>&1 | head -30 ;;
            *)    head -30 "$f" 2>&1 ;;
        esac
        echo "--- Ende $(basename "$f") ---"
        echo
    done
}

# ===========================================================================
abschnitt "1. AMPlify"
# ===========================================================================
erzeuge_env amp-amplify

# Version: --version existiert moeglicherweise nicht. nf-core liest sie aus
# --help ("AMPlify v..."), also beides versuchen -- der Versionsstring geht in
# den Cache-Fingerprint, sein Format muss bekannt sein.
versuch conda run -n amp-amplify AMPlify --version
echo
echo "\$ conda run -n amp-amplify AMPlify --help"
conda run -n amp-amplify AMPlify --help 2>&1 | head -40
echo "[exit ${PIPESTATUS[0]}]"

mkdir -p "$ARBEIT/amplify"
versuch conda run -n amp-amplify AMPlify -s "$FASTA" -od "$ARBEIT/amplify"
alles_zeigen "$ARBEIT/amplify"

# ===========================================================================
abschnitt "2. Macrel"
# ===========================================================================
erzeuge_env amp-macrel

versuch conda run -n amp-macrel macrel --version

# --keep-negatives ist PFLICHT: ohne das Flag gibt Macrel nur die Sequenzen
# aus, die es fuer AMPs haelt, und laesst die is_AMP-Spalte weg.
mkdir -p "$ARBEIT/macrel"
versuch conda run -n amp-macrel macrel peptides \
    --fasta "$FASTA" --output "$ARBEIT/macrel" --keep-negatives
alles_zeigen "$ARBEIT/macrel"

# Zum Vergleich einmal OHNE das Flag -- belegt, dass Zeilen fehlen.
abschnitt "2b. Macrel ohne --keep-negatives (Gegenprobe)"
mkdir -p "$ARBEIT/macrel_ohne"
versuch conda run -n amp-macrel macrel peptides \
    --fasta "$FASTA" --output "$ARBEIT/macrel_ohne"
alles_zeigen "$ARBEIT/macrel_ohne"

abschnitt "3. Fertig"
date -Is
echo
echo "Bericht liegt unter:"
echo "  $BERICHT"
echo
echo "Diese eine Datei zurueckgeben. Arbeitsordner (wird nicht geloescht):"
echo "  $ARBEIT"
