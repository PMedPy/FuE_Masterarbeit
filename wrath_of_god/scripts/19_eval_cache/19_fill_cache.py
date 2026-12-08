"""Score-Cache fuer den Eval-Lauf warmrechnen -- ein Scorer je Job.

Der Evaluator-Cache ist **allein ueber die Sequenz geschluesselt**, eine
Datei je `scorer.fingerprint`. Daraus folgt alles Weitere:

  * Set-Namen, Spaltenschema und die Teil-A-Entscheidungen spielen hier
    keine Rolle. Gebraucht wird nur die Vereinigungsmenge aller Sequenzen.
    Das Warmrechnen ist damit vom offenen Set-Renaming entkoppelt.
  * Eine Sequenz, die in mehreren Saetzen steht, wird einmal gerechnet.
  * VERSCHIEDENE Scorer duerfen parallel laufen: verschiedene
    Fingerabdruecke, verschiedene Dateien. DERSELBE Scorer darf es NICHT --
    zwei Prozesse auf einer Cache-Datei verlieren Schreibvorgaenge. Das
    steht so auch im Docstring des Evaluators, und cache_cpu.slurm haelt
    sich daran: ein Array-Task je Werkzeug, nie zwei auf demselben.

Nicht-kanonische Sequenzen fliegen VOR dem Bau des SequenceSet raus.
SequenceSet.__post_init__ prueft das Alphabet und wirft sonst, bevor ein
subset() ueberhaupt greifen koennte -- derselbe Grund, aus dem
13_eval_panel.py an der Decke scheitert.

Zwei Betriebsarten:

    --bestand       Nur nachsehen, nichts rechnen. Liest die vorhandenen
                    Cache-Dateien und meldet je Datei, wie viel vom Pool
                    schon drinsteht. Laedt kein Modell, dauert Sekunden,
                    gehoert vor jede Jobeinreichung.

    --scorer A B    Die genannten Scorer ueber den Pool laufen lassen.

Aufruf:

    python 19_fill_cache.py --bestand
    python 19_fill_cache.py --scorer macrel
    python 19_fill_cache.py --scorer apex progen2 esm2_pppl
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from aguirre.config import (
    CACHE_DIR,
    RESULTS_DIR,
    SPLIT_DIR,
    TRACKED_DIR,
    Config,
)
from aguirre.evaluation import (
    ESMPseudoPerplexityScorer,
    Evaluator,
    ProGen2Scorer,
    Scorer,
    SequenceSet,
    baue_scorer,
)
from aguirre.panel import (
    AMPlifyScorer,
    AntiBP3Scorer,
    HemoPIScorer,
    MacrelRohScorer,
    MacrelScorer,
    ShuffleScorer,
)

# (Pfad, Spalte mit dem Kanonisch-Flag oder None). Die Reihenfolge ist nur
# fuer die Ausgabe; der Pool wird ohnehin dedupliziert.
SAETZE: dict[str, tuple[Path, str | None]] = {
    "test_amps":     (SPLIT_DIR / "real_amps_test.csv", "kanonisch"),
    "shuffled":      (SPLIT_DIR / "real_amps_test_shuffle.csv", None),
    "uniprot":       (SPLIT_DIR / "uniprot_lower.csv", None),
    "random_len":    (SPLIT_DIR / "random_len.csv", None),
    "torres":        (TRACKED_DIR / "torres_cellbiomaterial.csv", None),
    "aguirre_small": (RESULTS_DIR / "50k_samples" / "aguirre-small_50k.csv", None),
    "aguirre_big":   (RESULTS_DIR / "50k_samples" / "ampdiffusion_650M_50k.csv", None),
}

SCORE_CACHE: Path = CACHE_DIR / "scores"

# Welcher Scorer auf welche Hardware gehoert. Nur Dokumentation fuer den
# Menschen, der die Jobs abschickt -- das Skript selbst zwingt nichts.
CPU_WERKZEUGE: tuple[str, ...] = ("macrel", "macrel_roh", "amplify", "antibp3", "hemopi")
GPU_WERKZEUGE: tuple[str, ...] = ("apex", "progen2", "esm2_pppl", "shuffle_esm2")
OHNE_BESCHLEUNIGER: tuple[str, ...] = ("aa_entropy", "ident_bekannt")


def baue(name: str, cfg: Config) -> Scorer:
    """Scorer-Name -> Instanz.

    Die eingebauten fuenf kommen aus baue_scorer(); die Panel-Scorer und
    der Shuffle-Dekorator stehen dort nicht und werden hier ergaenzt.
    """
    panel: dict[str, Callable[[], Scorer]] = {
        "macrel":  MacrelScorer,
        # Lauf A ("wie erzeugt"): stellt jeder Sequenz ein M voran, damit
        # Macrel nach dem Entfernen seines Initiator-Methionins exakt das
        # Original bewertet -- dieselbe Eingabe wie AMPlify und AntiBP3.
        # Eigene Spalten, eigener Fingerabdruck, eigener Cache.
        "macrel_roh": MacrelRohScorer,
        "amplify": AMPlifyScorer,
        "antibp3": AntiBP3Scorer,
        "hemopi":  HemoPIScorer,
        "shuffle_esm2": lambda: ShuffleScorer(
            inner=ESMPseudoPerplexityScorer(cfg),
            ppl_column="pppl_esm2",
            n_perm=cfg.shuffle_score_n_perm,
            seed=cfg.shuffle_score_seed,
            min_distinct=cfg.shuffle_score_min_distinct,
        ),
        "shuffle_progen2": lambda: ShuffleScorer(
            inner=ProGen2Scorer(cfg),
            ppl_column="ppl_progen2",
            n_perm=cfg.shuffle_score_n_perm,
            seed=cfg.shuffle_score_seed,
            min_distinct=cfg.shuffle_score_min_distinct,
        ),
    }
    if name in panel:
        return panel[name]()
    return baue_scorer([name], cfg)[0]


def pool_laden(alphabet: set[str], leise: bool = False) -> list[str]:
    """Alle Saetze einlesen, nicht-kanonische verwerfen, deduplizieren.

    Parameters
    ----------
    alphabet
        Erlaubte Zeichen (cfg.AS_alphabet).
    leise
        True -> keine Tabelle ausgeben.

    Returns
    -------
    list of str
        Eindeutige Sequenzen in stabiler Reihenfolge.
    """
    alle: list[str] = []
    if not leise:
        print(f"{'Satz':16s} {'roh':>9s} {'kanonisch':>10s}")
    for name, (pfad, flagge) in SAETZE.items():
        if not pfad.is_file():
            raise FileNotFoundError(f"{name}: {pfad} fehlt.")
        d = pd.read_csv(pfad)
        if "sequence" not in d.columns:
            raise ValueError(f"{name}: keine Spalte 'sequence' in {pfad.name}, "
                             f"vorhanden: {list(d.columns)[:8]}")
        s = d["sequence"].astype(str).str.strip().str.upper()
        if flagge and flagge in d.columns:
            s = s[d[flagge].astype(bool)]
        kanonisch = s.map(lambda x: bool(x) and not (set(x) - alphabet))
        if not leise:
            print(f"{name:16s} {len(s):>9,d} {int(kanonisch.sum()):>10,d}")
        alle.extend(s[kanonisch].tolist())

    pool = list(dict.fromkeys(alle))
    if not leise:
        laengen = pd.Series([len(x) for x in pool])
        print(f"\n{len(alle):,} kanonisch -> {len(pool):,} eindeutig "
              f"({len(alle) - len(pool):,} Duplikate gespart) | "
              f"Laenge {laengen.min()}..{laengen.max()}, "
              f"Median {laengen.median():.0f}")
    return pool


def bestand(pool: list[str]) -> None:
    """Vorhandene Cache-Dateien gegen den Pool halten, ohne zu rechnen.

    Bewusst ueber die DATEINAMEN und nicht ueber Scorer-Instanzen: der
    Dateiname IST der Fingerabdruck, und so laedt diese Auskunft kein
    einziges Modell. ProGen2 nur zum Nachzaehlen zu instanziieren hiesse,
    764 Mio. Parameter fuer eine Zahl zu laden.
    """
    print(f"\n{'=' * 78}\nBESTAND in {SCORE_CACHE}\n{'=' * 78}")
    if not SCORE_CACHE.is_dir():
        print("Verzeichnis existiert nicht -- alle Scorer rechnen von vorn.")
        return

    dateien = sorted(SCORE_CACHE.glob("*.parquet"))
    if not dateien:
        print("Keine Cache-Datei vorhanden.")
        return

    pset = set(pool)
    print(f"{'Fingerabdruck':52s} {'Zeilen':>9s} {'vom Pool':>9s} {'fehlen':>9s}")
    for f in dateien:
        try:
            idx = pd.read_parquet(f, columns=[]).index
        except Exception as fehler:                          # noqa: BLE001
            print(f"{f.stem:52s}   nicht lesbar: {fehler}")
            continue
        drin = len(pset & set(idx.astype(str)))
        print(f"{f.stem:52s} {len(idx):>9,d} {drin:>9,d} {len(pset) - drin:>9,d}")

    print("\nEin Fingerabdruck, der hier fehlt, rechnet von vorn. Achtung bei "
          "esm2_pppl: der Fingerabdruck traegt den Modellnamen, ein Wechsel "
          "von 8M auf 150M macht den alten Cache also wertlos.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scorer", nargs="+", default=None,
                   help=f"Zu rechnende Scorer. CPU: {' '.join(CPU_WERKZEUGE)} | "
                        f"GPU: {' '.join(GPU_WERKZEUGE)} | "
                        f"egal: {' '.join(OHNE_BESCHLEUNIGER)}")
    p.add_argument("--bestand", action="store_true",
                   help="Nur nachsehen, was schon im Cache liegt. Rechnet nichts.")
    p.add_argument("--limit", type=int, default=None,
                   help="Nur die ersten N Sequenzen des Pools. Zum Probelauf.")
    p.add_argument("--cache-dir", type=Path, default=SCORE_CACHE)
    args = p.parse_args()

    if not args.scorer and not args.bestand:
        p.error("Entweder --scorer oder --bestand angeben.")

    cfg = Config()
    # Muss zu 13_eval_panel.py passen, sonst zeigt der Fingerabdruck von
    # esm2_pppl auf eine andere Cache-Datei als im Eval-Lauf.
    cfg.esm_scorer_model_name = "esm2_t30_150M_UR50D"
    cfg.esm_scorer_embed_dim = 640

    pool = pool_laden(set(cfg.AS_alphabet))
    if args.limit:
        pool = pool[: args.limit]
        print(f"--limit: gerechnet wird nur mit {len(pool):,} Sequenzen.")

    if args.bestand:
        bestand(pool)
        if not args.scorer:
            return 0

    seqset = SequenceSet(name="pool", data=pd.DataFrame({"sequence": pool}))

    fehler = 0
    for name in args.scorer or []:
        print(f"\n{'=' * 78}\n{name}\n{'=' * 78}", flush=True)
        t0 = time.perf_counter()
        try:
            scorer = baue(name, cfg)
            print(f"Fingerabdruck: {scorer.fingerprint}", flush=True)
            ev = Evaluator([scorer], cache_dir=args.cache_dir)
            erg = ev.run(seqset)
        except Exception as ausnahme:                        # noqa: BLE001
            import traceback
            print(f"FEHLER nach {time.perf_counter() - t0:.0f} s:\n"
                  f"{traceback.format_exc()}")
            fehler += 1
            continue

        dauer = time.perf_counter() - t0
        bewertet = int(erg.data[scorer.columns[0]].notna().sum())
        print(f"{dauer / 60:.1f} min | {bewertet:,} von {len(pool):,} bewertet "
              f"({bewertet / len(pool):.1%})", flush=True)

    if fehler:
        print(f"\n{fehler} Scorer gescheitert.")
        return 1
    print("\nFertig.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
