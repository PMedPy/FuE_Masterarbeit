#!/usr/bin/env python

"""Permutierter Boden: real_amps_test gemischt.

Die mittlere Sprosse der Bodenleiter aus extern/zufall.py:

    zufall      unabhaengige Ziehung      -- irgendetwas gelernt?
    permutiert  echte AMPs gemischt       -- Reihenfolge oder nur Komposition?
    uniprot     echte Nicht-AMP-Fragmente -- spezifisch?

Permutation haelt Komposition, Laenge, Nettoladung und mittlere
Hydrophobizitaet EXAKT konstant und zerstoert nur die Reihenfolge. Damit
beantwortet dieser Boden eine Frage, die keiner der beiden anderen stellt:
lesen Macrel, AMPlify und AntiBP3 die Reihenfolge ueberhaupt, oder sind sie
Kompositionsdetektoren? Bleibt die Panelrate hier hoch, misst T2 den
K/R-Gehalt und nicht die Sequenz.

Der ShuffleScorer beantwortet das NICHT. Er fragt, was ProGen2 von der
Reihenfolge haelt -- pro Sequenz, gepaart, auf der Perplexitaetsskala. Diese
Datei fragt, was das Vote-Panel davon haelt. Zwei Fragen, zwei Werkzeuge.

Drei Entscheidungen, die man im Code nicht sieht:

1. Quelle ist real_amps_test.csv, nicht die FASTA daneben, gefiltert auf
   kanonisch == True. Die Datei enthaelt 24 417 Eintraege, davon 19 672
   kanonisch; SequenceSet.__post_init__ lehnt die anderen beim Bauen ab, der
   Boden waere also teilweise nicht ladbar. Und im Panel wird genau die
   kanonische Teilmenge als Decke bewertet -- nur so haben Decke und Boden
   dieselbe Kompositionsbasis, und darum geht es hier.
2. Eine Permutation pro Sequenz, nicht mehrere. Dann ist n identisch mit der
   Decke, und jede Bodenzeile ist die gepaarte Kontrolle ihrer Deckenzeile
   (Spalte original_id). Das laesst spaeter auch einen gepaarten Test zu.
3. Kein Deduplizieren, anders als in zufall.py. Deduplizieren wuerde die
   Paarung zerreissen; der Duplikatanteil steht in T1 ohnehin.

identisch_mit_original markiert Zeilen, bei denen die Permutation die
Originalsequenz zurueckgegeben hat. Bei Laenge 1 ist das zwangslaeufig so,
bei niedrigkomplexen Sequenzen haeufig (KKKWKKKK hat 8 unterscheidbare
Permutationen). Diese Zeilen sind kein Boden, sondern Decke -- die Zahl
steht unten im Ausdruck und gehoert ins Lauf-Manifest.

Noch anzupassen, sobald dieser Boden benutzt wird:
    - report.py: BOEDEN um den Setnamen ergaenzen (Davids Datei)
    - extern/zufall.py: der Docstring sagt, die mittlere Sprosse werde nicht
      gebaut. Das stimmt ab jetzt nicht mehr.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from aguirre.config import Config, SPLIT_DIR
from aguirre.extern.uniprot import schreibe

QUELLE: Path = SPLIT_DIR / "real_amps_test.csv"
ZIEL: Path = SPLIT_DIR / "real_amps_test_shuffle.fasta"

cfg = Config()
rng = np.random.default_rng(cfg.seed)

alle = pd.read_csv(QUELLE)
decke = alle[alle["kanonisch"]].reset_index(drop=True)

# permutation() auf der Zeichenliste, nicht auf dem String: einen String
# behandelt numpy als 0-d-Objekt und gibt ihn unveraendert zurueck.
gemischt = ["".join(rng.permutation(list(seq))) for seq in decke["sequence"]]

boden = pd.DataFrame({
    "id": "SHUF_" + decke["id"].astype(str),
    "sequence": gemischt,
    "kanonisch": True,
    "herkunft": "permutiert_real_amps_test",
    "original_id": decke["id"],
    "identisch_mit_original": [g == o for g, o in zip(gemischt, decke["sequence"])],
})
boden["sequence_length"] = boden["sequence"].str.len()

n_identisch = int(boden["identisch_mit_original"].sum())
n_duplikate = len(boden) - boden["sequence"].nunique()

print(f"[shuffle-boden] Seed {cfg.seed}")
print(f"[shuffle-boden] {len(decke)} von {len(alle)} kanonisch -> "
      f"{len(boden)} permutiert")
print(f"[shuffle-boden] {n_identisch} Permutationen identisch mit dem Original "
      f"({100 * n_identisch / len(boden):.2f} %)")
print(f"[shuffle-boden] {n_duplikate} Duplikate im Boden")
print(f"[shuffle-boden] Laenge: Median {boden['sequence_length'].median():.0f}, "
      f"min {boden['sequence_length'].min()}, "
      f"max {boden['sequence_length'].max()}")
schreibe(boden, ZIEL)
