#!/usr/bin/env python
"""16: Permutierter Boden -> real_amps_test gemischt.

Mittlere Sprosse der Bodenleiter (siehe extern/zufall.py): Permutation
haelt Komposition, Laenge, Nettoladung und mittlere Hydrophobizitaet
exakt konstant und zerstoert nur die Reihenfolge. Bleibt die Panelrate
hier hoch, messen Macrel, AMPlify und AntiBP3 den K/R-Gehalt und nicht
die Sequenz. Nicht zu verwechseln mit dem ShuffleScorer: der fragt
dasselbe fuer ProGen2, pro Sequenz und auf der Perplexitaetsskala.

Drei Entscheidungen, die man im Code nicht sieht:

1. Quelle ist real_amps_test.csv mit kanonisch == True, weil das
Panel genau
   diese Teilmenge als Decke bewertet, nur so haben Decke und Boden
   dieselbe Kompositionsbasis.
2. Eine Permutation je Sequenz, nicht mehrere: dann ist n identisch
mit der
   Decke und jede Bodenzeile die gepaarte Kontrolle ihrer Deckenzeile
   (Spalte original_id), was einen gepaarten Test zulaesst.
3. Kein Deduplizieren, anders als in zufall.py, dass zerrisse
die Paarung.

identisch_mit_original markiert Zeilen, bei denen die Permutation die
Originalsequenz ergab (bei Laenge 1 zwangslaeufig, bei niedriger
Komplexitaet haeufig). Diese Zeilen sind kein Boden, sondern Decke; die
Zahl gehoert ins Lauf-Manifest.
"""


# === 0 Importe ===

# Extern:
from pathlib import Path

import numpy as np
import pandas as pd

# Aus Projekt:
from aguirre.config import Config, SPLIT_DIR
from aguirre.extern.uniprot import schreibe


# === 1 Pfade ===

QUELLE: Path = SPLIT_DIR / "real_amps_test.csv"
ZIEL: Path = SPLIT_DIR / "real_amps_test_shuffle.fasta"

cfg = Config()
rng = np.random.default_rng(cfg.seed)


# === 2 Boden bauen ===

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
print(f"[shuffle-boden] {n_identisch} Permutationen identisch mit dem "
      f"Original "
      f"({100 * n_identisch / len(boden):.2f} %)")
print(f"[shuffle-boden] {n_duplikate} Duplikate im Boden")
print(f"[shuffle-boden] Laenge: Median "
      f"{boden['sequence_length'].median():.0f}, "
      f"min {boden['sequence_length'].min()}, "
      f"max {boden['sequence_length'].max()}")
schreibe(boden, ZIEL)
