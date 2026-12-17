"""18: Durchsatz der vier Fremdtool-Scorer messen, an einem
echten Chunk.

Der Rauchtest (17_test_tools.py) hat gezeigt, dass die Werkzeuge laufen.
Seine Zeiten sind aber reine Startzeiten: bei 13 Sequenzen ist der
Prozessstart der ganze Aufwand, und AMPlify ist dort nicht langsam beim
Rechnen, sondern beim Importieren von TensorFlow 1.10.

Dieses Skript trennt die beiden Anteile, indem es jedes Werkzeug zweimal
aufruft: einmal mit wenigen Sequenzen, einmal mit einem vollen Chunk:

    t_klein = Start + n_klein * c
    t_chunk = Start + n_chunk * c
    ---------------------------------
    c       = (t_chunk - t_klein) / (n_chunk - n_klein)
    Start   = t_klein - n_klein * c

c ist die Kosten je Sequenz, Start der Festpreis pro Aufruf. Erst damit
laesst sich der Eval-Lauf gegen das 48-Stunden-Limit rechnen, denn der
Aufwand skaliert nicht mit der Zahl der Sequenzen allein, sondern mit
Chunks * Start + Sequenzen * c.

Kein Evaluator und Kein Cache. Mit Cache waere der zweite Aufruf gratis
und die Messung wertlos.

n_chunk ist per Default 5000 und damit genau die chunk_size der Scorer:
ein Aufruf, ein Prozessstart. Groessere Werte messen zusaetzlich das
Stueckeln und verfaelschen Start.
"""


# === 0 Importe ===

# Extern:
from __future__ import annotations

import argparse
import time
import traceback
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import pandas as pd

# Aus Projekt:
from aguirre.evaluation import Scorer
from aguirre.panel import AMPlifyScorer, AntiBP3Scorer, HemoPIScorer, MacrelScorer


# === 1 Eingabe und Scorer ===

# Nur zum Rechnen der Projektionstabelle, nicht als Behauptung ueber den
# echten Lauf.
PROJEKTIONEN: tuple[int, ...] = (20_000, 50_000, 100_000, 200_000)

SCORER: dict[str, Callable[[], Scorer]] = {
    "macrel": MacrelScorer,
    "amplify": AMPlifyScorer,
    "antibp3": AntiBP3Scorer,
    "hemopi": HemoPIScorer,
}


def fasta_lesen(pfad: Path) -> list[str]:
    """Sequenzen einer FASTA lesen, Reihenfolge erhalten.

    Eigener Leser statt Biopython: eine Abhaengigkeit weniger in
    fue-amp, und mehr als Kopfzeile-plus-Sequenz braucht es hier nicht.

    Args:
        pfad: Pfad zur FASTA.

    Returns:
        list of str: Die Sequenzen in Dateireihenfolge, Grossbuchstaben.
    """
    seqs: list[str] = []
    teile: list[str] = []
    for zeile in pfad.read_text().splitlines():
        if zeile.startswith(">"):
            if teile:
                seqs.append("".join(teile).upper())
                teile = []
        elif zeile.strip():
            teile.append(zeile.strip())
    if teile:
        seqs.append("".join(teile).upper())
    return seqs


# === 2 Attribut-Weichen ===

def traeger(scorer: Scorer) -> object:
    """Das Objekt, das die SubprocessScorer-Attribute wirklich traegt.

    AntiBP3Scorer buendelt drei Koepfe und hat selbst weder
    tool_version() noch chunk_size, min_len oder max_len. Jede Abfrage
    solcher Attribute muss deshalb ueber diese Weiche laufen.
    """
    koepfe = getattr(scorer, "koepfe", None)
    if not koepfe:
        return scorer
    return koepfe[getattr(scorer, "VOTE_KOPF", next(iter(koepfe)))]


def version_von(scorer: Scorer) -> str:
    """Werkzeugversion lesen, notfalls beim Vote-Kopf."""
    try:
        # type: ignore[attr-defined]
        return traeger(scorer).tool_version()
    except Exception as fehler:                              # noqa: BLE001
        return f"<nicht lesbar: {fehler}>"


# === 3 Messung ===

def messen(scorer: Scorer, seqs: Sequence[str]) -> tuple[float, int, int]:
    """Einen Aufruf stoppen.

    Returns:
        tuple: (Sekunden, Zeilen zurueck, davon bewertet).
    """
    t0 = time.perf_counter()
    erg = scorer.score(list(seqs))
    dauer = time.perf_counter() - t0
    bewertet = int(erg[scorer.columns[0]].notna().sum())
    return dauer, len(erg), bewertet


def bench(name: str, baue: Callable[[], Scorer], seqs: Sequence[str],
          n_klein: int) -> dict[str, float | str | int] | None:
    """Ein Werkzeug zweimal aufrufen und die Anteile trennen.

    Returns:
        dict or None: Eine Zeile fuer die Ergebnistabelle, oder None
        bei Fehlschlag.
    """
    print(f"\n{'=' * 72}\n{name}\n{'=' * 72}", flush=True)
    try:
        scorer = baue()
    except Exception:
        print(f"FEHLER beim Erzeugen:\n{traceback.format_exc()}")
        return None

    try:
        chunk = getattr(traeger(scorer), "chunk_size", "?")
        print(f"chunk_size {chunk} | {len(seqs)} Sequenzen", flush=True)
        t_klein, _, b_klein = messen(scorer, seqs[:n_klein])
        print(f"  {n_klein:>6d} Sequenzen: {t_klein:7.1f} s  "
              f"({b_klein} bewertet)", flush=True)
        t_chunk, n_zeilen, b_chunk = messen(scorer, seqs)
        print(f"  {len(seqs):>6d} Sequenzen: {t_chunk:7.1f} s  "
              f"({b_chunk} bewertet)", flush=True)
    except Exception:
        print(f"FEHLER in score():\n{traceback.format_exc()}")
        return None

    n_chunk = len(seqs)
    if n_chunk <= n_klein:
        raise ValueError(f"--n ({n_chunk}) muss groesser als --n-klein "
                         f"({n_klein}) sein, sonst gibt es nichts zu trennen.")

    je_seq = (t_chunk - t_klein) / (n_chunk - n_klein)
    start = t_klein - n_klein * je_seq

    # Ein negativer Start heisst: der kleine Aufruf war im Verhaeltnis
    # zu teuer. Dann ist das Modell "Start + n*c" zu einfach, und die
    # Projektion ist eine Obergrenze, kein Schaetzwert, deshalb wird
    # es gemeldet.
    if start < 0:
        print(f"  WARNUNG: Start rechnerisch negativ ({start:.1f} s). Das "
              f"Modell Start+n*c passt hier nicht; Projektion als Obergrenze "
              f"lesen.")

    print(f"  -> Start {max(start, 0.0):.1f} s | je Sequenz "
          f"{je_seq * 1000:.1f} ms | {n_chunk / t_chunk:.0f} Seq/s brutto")

    return {
        "werkzeug": scorer.name,
        "version": version_von(scorer),
        "n_klein": n_klein,
        "t_klein_s": round(t_klein, 2),
        "n_chunk": n_chunk,
        "t_chunk_s": round(t_chunk, 2),
        "zeilen": n_zeilen,
        "bewertet": b_chunk,
        "anteil_bewertet": round(b_chunk / n_chunk, 4),
        "start_s": round(max(start, 0.0), 2),
        "je_sequenz_ms": round(je_seq * 1000, 3),
        "brutto_seq_pro_s": round(n_chunk / t_chunk, 1),
    }


# === 4 Hochrechnung ===

def projektion(zeilen: list[dict], chunk: int) -> pd.DataFrame:
    """Laufzeit je Werkzeug fuer mehrere Gesamtgroessen hochrechnen.

    Chunks * Start + Sequenzen * c, aufgerundet auf ganze Chunks.
    """
    daten = []
    for z in zeilen:
        eintrag: dict[str, object] = {"werkzeug": z["werkzeug"]}
        for total in PROJEKTIONEN:
            n_chunks = -(-total // chunk)                    # aufrunden
            sek = n_chunks * float(z["start_s"]) + total * float(z["je_sequenz_ms"]) / 1000
            eintrag[f"{total // 1000}k"] = f"{sek / 3600:.2f} h"
        daten.append(eintrag)
    return pd.DataFrame(daten)


# === 5 Aufruf ===

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fasta", type=Path,
        default=Path(
            "wrath_of_god/data_tracked/eval_sets/panel_ania_input_aguirre_big.fasta"),
        help="Eingabe. Default ist ein Panel-Satz mit 5000 Sequenzen.",
    )
    p.add_argument("--n", type=int, default=5000,
                   help="Groesse des vollen Aufrufs. Default 5000 = "
                        "chunk_size.")
    p.add_argument("--n-klein", type=int, default=50,
                   help="Groesse des kleinen Aufrufs zum Messen des Starts.")
    p.add_argument(
    "--tools",
    nargs="+",
    default=list(SCORER),
     choices=list(SCORER))
    p.add_argument("--out", type=Path, default=None,
                   help="Zielordner. Default runs/bench_tools_<datum>.")
    args = p.parse_args()

    if not args.fasta.is_file():
        print(f"FEHLER: {args.fasta} nicht gefunden.")
        return 1

    alle = fasta_lesen(args.fasta)
    seqs = alle[: args.n]
    if len(seqs) < args.n:
        print(f"WARNUNG: {args.fasta.name} hat nur {len(alle)} Sequenzen, "
              f"gemessen wird mit {len(seqs)}.")
    laengen = pd.Series([len(s) for s in seqs])
    print(f"{args.fasta.name}: {len(seqs)} Sequenzen | Laenge "
          f"{laengen.min()}..{laengen.max()}, Median {laengen.median():.0f}")

    zeilen = [z for name in args.tools
              if (z := bench(name, SCORER[name], seqs, args.n_klein)) is not None]

    if not zeilen:
        print("\nKein Werkzeug gelaufen.")
        return 1

    tab = pd.DataFrame(zeilen)
    ziel = args.out or Path(
        f"wrath_of_god/runs/bench_tools_{datetime.now():%Y-%m-%d_%H%M}")
    ziel.mkdir(parents=True, exist_ok=True)
    tab.to_csv(ziel / "bench.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(f"\n{'=' * 72}\nMESSUNG\n{'=' * 72}")
        print(tab.to_string(index=False))
        print(
            f"\n{'=' * 72}\nPROJEKTION (Chunks * Start + Sequenzen * "
            f"c)\n{'=' * 72}")
        print(projektion(zeilen, args.n).to_string(index=False))

    print(f"\nGeschrieben: {ziel / 'bench.csv'}")
    print("Die Projektion gilt je Werkzeug und seriell. Laufen die Scorer "
          "nacheinander im selben Job, addieren sich die Spalten.")

    if len(zeilen) < len(args.tools):
        print(f"\n{len(args.tools) - len(zeilen)} Werkzeug(e) gescheitert.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
