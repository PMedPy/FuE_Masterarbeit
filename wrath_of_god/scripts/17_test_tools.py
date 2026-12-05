"""Rauchtest der vier Fremdtool-Scorer: Macrel, AMPlify, AntiBP3, HemoPI2.

Prueft nicht, ob die Zahlen stimmen, sondern ob die Werkzeuge auf diesem
Rechner ueberhaupt anlaufen und sich an ihre eigenen Gates halten.

Warum eigenes Skript und nicht ein Lauf von 13_eval_panel.py:

  * Dreizehn fest eingebaute Sequenzen, keine Datei als Eingabe. Ein
    Rauchtest, der an einem Pfad scheitern kann, prueft den Pfad und
    nicht das Werkzeug.
  * Kein Evaluator, kein Cache. Der Cache wuerde beim zweiten Lauf einen
    Fehlschlag verdecken, und genau der zweite Lauf ist der, den man nach
    einer Reparatur macht.
  * Jedes Werkzeug in seinem eigenen try. Ein Job soll das vollstaendige
    Bild liefern, nicht das erste Problem.

Die dreizehn Sequenzen sind keine Stichprobe, sondern Sonden: je eine an
jeder Gate-Grenze der vier Werkzeuge (3, 8, 40, 50) plus eine mit
X. Was NaN werden muss, leitet das Skript aus den Klassenattributen des
Scorers ab und vergleicht es mit dem, was zurueckkommt. Damit faellt auch
der stille Fall auf: AntiBP3 kuerzt ueber 50 Reste ohne Warnung, HemoPI2
ueber 40 -- ein Werkzeug, das dort eine Zahl liefert statt NaN, hat
gekuerzt und die Zahl gehoert nicht zu der Sequenz, die wir gefragt haben.

Aufruf (normal als SLURM-Job, siehe scripts/test_tools.slurm):

    python wrath_of_god/scripts/17_test_tools.py
    python wrath_of_god/scripts/17_test_tools.py --tools macrel hemopi
    python wrath_of_god/scripts/17_test_tools.py --amplify beide

Exitcode 0 nur, wenn jedes angeforderte Werkzeug gelaufen ist UND sein
Gate eingehalten hat. Sonst 1, damit `sacct` den Job als FAILED zeigt.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from collections.abc import Callable, Sequence

import pandas as pd

from aguirre.evaluation import Scorer
from aguirre.panel import AMPlifyScorer, AntiBP3Scorer, HemoPIScorer, MacrelScorer

NICHT_KANONISCH = set("BJOUXZ")

# Name -> Sequenz. Die Namen stehen in der Ausgabe, also sprechend halten.
PROBEN: dict[str, str] = {
    # Bekannte AMPs. Erwartung: hohe p_macrel / p_amplify / p_antibp3.
    "magainin2":   "GIGKFLHSAKKFGKAFVGEIMNS",          # 23
    "melittin":    "GIGAVLKVLTTGLPALISWIKRKRQQ",       # 26, stark haemolytisch
    "buforin2":    "TRSSRAGLQFPVGRVHRLLRK",            # 21
    "indolicidin": "ILPWKWPWWPWRR",                    # 13
    # Negativkontrolle: ungeladen, kein amphipathisches Muster.
    "negativ":     "DDEEGGSSDDEEGGSS",                 # 16
    # Gate-Sonden.
    "len2":        "KK",                               # < HemoPI (3)
    "len4":        "KWKL",                             # < AntiBP3 (8)
    "len8":        "KWKLFKKI",                          # genau AntiBP3-Minimum
    "len40":       "KWKLFKKIGAVLKVLTTGLPALISWIKRKRQQGIGKFLHS",   # genau HemoPI-Maximum
    "len41":       "KWKLFKKIGAVLKVLTTGLPALISWIKRKRQQGIGKFLHSA",  # 1 ueber HemoPI
    "len50":       "KWKLFKKIGAVLKVLTTGLPALISWIKRKRQQGIGKFLHSAKKFGKAFVG",  # genau AntiBP3-Maximum
    "len51":       "KWKLFKKIGAVLKVLTTGLPALISWIKRKRQQGIGKFLHSAKKFGKAFVGE",  # 1 ueber AntiBP3
    # Nicht-kanonisch: muss bei allen vier NaN werden.
    "mit_x":       "GIGKFLHSAKKXGKAFVGEIMNS",          # 23, enthaelt X
}


def gate_von(scorer: Scorer) -> tuple[int | None, int | None, bool]:
    """Gate-Grenzen eines Scorers lesen, auch wenn er Koepfe buendelt.

    AntiBP3Scorer ist ein einfacher Scorer ohne eigene Grenzen; seine drei
    Koepfe teilen sich ein Gate. Deshalb nicht hart auf die Klasse pruefen,
    sondern auf das Vorhandensein der Attribute.

    Parameters
    ----------
    scorer
        Der zu befragende Scorer.

    Returns
    -------
    tuple
        (min_len, max_len, erlaubt_nicht_kanonisch).
    """
    quelle = scorer
    koepfe = getattr(scorer, "koepfe", None)
    if koepfe:
        quelle = koepfe[getattr(scorer, "VOTE_KOPF", next(iter(koepfe)))]
    return (
        getattr(quelle, "min_len", None),
        getattr(quelle, "max_len", None),
        getattr(quelle, "erlaubt_nicht_kanonisch", False),
    )


def erwartet_nan(scorer: Scorer, seqs: Sequence[str]) -> list[bool]:
    """Welche Zeilen laut Gate des Scorers NaN sein muessen.

    Dieselbe Logik wie SubprocessScorer._gate(), hier aber bewusst zweites
    Mal ausgeschrieben: Wuerde der Test das Gate des Scorers aufrufen,
    pruefte er die Funktion gegen sich selbst.
    """
    lo, hi, roh_ok = gate_von(scorer)
    out: list[bool] = []
    for s in seqs:
        s = (s or "").strip().upper()
        out.append(
            not s
            or (lo is not None and len(s) < lo)
            or (hi is not None and len(s) > hi)
            or (not roh_ok and bool(set(s) & NICHT_KANONISCH))
        )
    return out


def pruefe(etikett: str, baue: Callable[[], Scorer]) -> bool:
    """Ein Werkzeug anlaufen lassen und sein Verhalten berichten.

    Baut den Scorer erst hier (per Callable), damit ein Konstruktorfehler
    -- etwa eine fehlende Conda-Umgebung -- schon als Fehlschlag dieses
    einen Werkzeugs gilt und nicht den Start des Skripts verhindert.

    Returns
    -------
    bool
        True, wenn gelaufen und Gate eingehalten.
    """
    print(f"\n{'=' * 72}\n{etikett}\n{'=' * 72}", flush=True)
    namen = list(PROBEN)
    seqs = [PROBEN[n] for n in namen]

    try:
        scorer = baue()
    except Exception:
        print(f"FEHLER beim Erzeugen des Scorers:\n{traceback.format_exc()}")
        return False

    lo, hi, roh_ok = gate_von(scorer)
    print(f"Gate: L {lo or '-'}..{hi or '-'}, nicht-kanonisch "
          f"{'erlaubt' if roh_ok else 'NaN'}")

    # Dieselbe Weiche wie in gate_von(): AntiBP3Scorer ist ein einfacher
    # Scorer ohne tool_version(), seine Koepfe haben eine.
    quelle = scorer
    koepfe = getattr(scorer, "koepfe", None)
    if koepfe:
        quelle = koepfe[getattr(scorer, "VOTE_KOPF", next(iter(koepfe)))]
    try:
        version = quelle.tool_version()
    except Exception as fehler:                              # noqa: BLE001
        version = f"<nicht lesbar: {fehler}>"
    print(f"Version: {version}\nFingerprint: ", end="")
    try:
        print(scorer.fingerprint)
    except Exception as fehler:                              # noqa: BLE001
        print(f"<nicht bildbar: {fehler}>")

    t0 = time.perf_counter()
    try:
        erg = scorer.score(seqs)
    except Exception:
        print(f"FEHLER in score() nach {time.perf_counter() - t0:.1f} s:\n"
              f"{traceback.format_exc()}")
        return False
    dauer = time.perf_counter() - t0

    # Vertrag: eine Zeile je Eingabe, in Eingabereihenfolge, genau die Spalten.
    if len(erg) != len(seqs):
        print(f"FEHLER: {len(erg)} Zeilen zurueck fuer {len(seqs)} Sequenzen.")
        return False
    if list(erg.columns) != list(scorer.columns):
        print(f"FEHLER: Spalten {list(erg.columns)}, erwartet "
              f"{list(scorer.columns)}.")
        return False

    soll = erwartet_nan(scorer, seqs)
    # Nur die erste Spalte entscheidet: die weiteren sind Ableitungen und
    # bei AntiBP3 absichtlich auch dort gefuellt, wo p_antibp3 NaN ist.
    ist = erg[scorer.columns[0]].isna().tolist()

    tab = pd.DataFrame({
        "sonde": namen,
        "L": [len(s) for s in seqs],
        "soll": ["NaN" if b else "Zahl" for b in soll],
        "ist": ["NaN" if b else "Zahl" for b in ist],
    })
    for spalte in scorer.columns[:4]:
        tab[spalte] = erg[spalte].to_numpy()
    tab["ok"] = ["" if a == b else "  <-- ABWEICHUNG" for a, b in zip(soll, ist)]

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\n{tab.to_string(index=False, float_format=lambda v: f'{v:.3f}')}")

    abweichungen = sum(a != b for a, b in zip(soll, ist))
    n_zahl = sum(not b for b in ist)
    print(f"\n{dauer:.1f} s fuer {len(seqs)} Sequenzen | "
          f"{n_zahl} bewertet, {len(seqs) - n_zahl} NaN | "
          f"{abweichungen} Gate-Abweichung(en)")

    if abweichungen:
        print("Gate nicht eingehalten. Bei 'soll NaN, ist Zahl' hat das "
              "Werkzeug stillschweigend gekuerzt -- die Zahl gehoert zu "
              "einer anderen Sequenz als der gefragten.")
        return False

    print("OK")
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tools", nargs="+", default=["macrel", "amplify", "antibp3", "hemopi"],
        choices=["macrel", "amplify", "antibp3", "hemopi"],
        help="Welche Werkzeuge pruefen. Default: alle vier.",
    )
    p.add_argument(
        "--amplify", default="container",
        choices=["container", "conda", "beide"],
        help="Welchen Weg AMPlify nehmen soll. 'container' = Pyxis per srun "
             "(Default des Scorers), 'conda' = Env amp-amplify, 'beide' = "
             "erst Container, dann Conda. Siehe Kopf von test_tools.slurm.",
    )
    args = p.parse_args()

    print(f"Python {sys.version.split()[0]} | pandas {pd.__version__}")
    print(f"{len(PROBEN)} Sonden, Laengen "
          f"{min(len(s) for s in PROBEN.values())}.."
          f"{max(len(s) for s in PROBEN.values())}")

    def amplify_container() -> Scorer:
        return AMPlifyScorer()

    def amplify_conda() -> Scorer:
        s = AMPlifyScorer()
        s.container_image = None        # Instanz, nicht Klasse: siehe Doku
        return s

    auftraege: list[tuple[str, Callable[[], Scorer]]] = []
    if "macrel" in args.tools:
        auftraege.append(("Macrel  (Vote + Haemolyse)", MacrelScorer))
    if "amplify" in args.tools:
        if args.amplify in ("container", "beide"):
            auftraege.append(("AMPlify (Vote) -- Pyxis-Container", amplify_container))
        if args.amplify in ("conda", "beide"):
            auftraege.append(("AMPlify (Vote) -- Conda amp-amplify", amplify_conda))
    if "antibp3" in args.tools:
        auftraege.append(("AntiBP3 (Vote, 3 Koepfe)", AntiBP3Scorer))
    if "hemopi" in args.tools:
        auftraege.append(("HemoPI2 (Haemolyse)", HemoPIScorer))

    ergebnisse = {etikett: pruefe(etikett, baue) for etikett, baue in auftraege}

    print(f"\n{'=' * 72}\nZUSAMMENFASSUNG\n{'=' * 72}")
    for etikett, ok in ergebnisse.items():
        print(f"  {'OK     ' if ok else 'FEHLER '} {etikett}")

    gescheitert = [e for e, ok in ergebnisse.items() if not ok]
    if gescheitert:
        print(f"\n{len(gescheitert)} von {len(ergebnisse)} gescheitert.")
        return 1
    print(f"\nAlle {len(ergebnisse)} gelaufen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
