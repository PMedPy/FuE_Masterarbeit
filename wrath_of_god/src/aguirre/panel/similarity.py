"""similarity: zwei Identitaetsmasse mit zwei verschiedenen Referenzen.

    max_ident_train     Referenz = nur unser Train-Split (15 507)
                        -> Memorisierungstest: hat das
                        Modell abgeschrieben?
    max_ident_bekannt   Referenz = breite AMP-DB (DRAMP + DBAASP + APD3 + neu)
                        -> Novelty: ist das Peptid neu fuer das Feld?

Hier werden Unterklasse statt zweiter Instanz von
KnownAMPSimilarityScorer, dort sind name und columns Klassenattribute,
zwei Instanzen hiessen also beide "ident_bekannt" und schrieben beide in
max_ident_bekannt, der Evaluator ueberschriebe die eine mit der anderen.
Umgebogen werden nur Name, Spalte und Fingerprint. score() benutzt
durchgaengig self.columns[0] und traegt unveraendert.

Bei Torres zeigte die Referenz auf torres_train.fasta (19 670, also
train + val + test und mehr), damit war max_ident_bekannt ein unscharfer
Memorisierungstest statt einer Novelty-Aussage. Die beiden Rollen
brauchen zwei Dateien.

Gemessen wird beide Male fident * qcov, der Anteil der Query, der
identisch zu etwas in der Referenz ist. Kein Treffer ergibt 0.0, nicht
NaN: "nichts gefunden" heisst maximal unaehnlich, also bestanden.
"""


from __future__ import annotations

from pathlib import Path

import pandas as pd

from aguirre.config import Config
from aguirre.evaluation import KnownAMPSimilarityScorer


class TrainSimilarityScorer(KnownAMPSimilarityScorer):
    """Maximale Identitaet zum eigenen Train-Split ->
    der Memorisierungstest.

    Der Fehlermodus, den weder Perplexitaet noch Entropie noch APEX
    sehen: ein Modell, das Trainingsdaten reproduziert, gewinnt in allen
    dreien. Referenz ist nur der Train-Split gegen alle 19 384 gerechnet
    saehe eine Sequenz, die einer Test-Sequenz gleicht, memoriert aus,
    obwohl das Modell sie nie gesehen hat.
    """

    name = "ident_train"
    columns = ["max_ident_train"]

    @property
    def fingerprint(self) -> str:
        # Die Eltern-Property hat "ident_bekannt" hart drin. Ohne das
        # Umbiegen sehen beide Varianten im Cache gleich aus, falls
        # jemand versehentlich dieselbe Referenz-FASTA einhaengt.
        return super().fingerprint.replace("ident_bekannt", self.name, 1)

    @classmethod
    def from_config(cls, cfg_in: Config) -> "TrainSimilarityScorer":
        """Baut den Scorer aus cfg.train_referenz_fasta.

        Default SPLIT_DIR / "real_amps_train.fasta", erzeugt von
        scripts/14_eval_external_data.py ueber
        schreibe_split_fasta("train").
        """
        return cls(
            referenz=cfg_in.train_referenz_fasta,
            cov_mode=cfg_in.similarity_cov_mode,
            coverage=cfg_in.similarity_coverage,
            evalue=cfg_in.similarity_evalue,
        )


def schreibe_split_fasta(
    split: str,
    split_csv: Path,
    alle_fasta: Path,
    out: Path,
) -> Path:
    """Schreibt die Sequenzen eines Splits als FASTA.

    Gebraucht als Referenz fuer TrainSimilarityScorer (split="train")
    und als Bewertungsmenge fuer die Decke im Panel (split="test").

    Args:
        split: "train" | "val" | "test". split_csv:
        data_tracked/split_t075.csv, Spalten id, cluster, split.
        alle_fasta: data/all19K_unclustered.faa, alle 19 384 Sequenzen
        mit ids. out: Zielpfad.

    Returns:
        out, damit der Aufruf direkt in einen Scorer-Konstruktor passt.

    Raises:
        ValueError: Split leer oder ids fehlen. Eine zu kleine
        Referenz macht
            ein generiertes Peptid faelschlich "neu", darum harter
            Abbruch statt stillem Durchreichen.
    """
    split_csv, alle_fasta, out = Path(split_csv), Path(alle_fasta), Path(out)
    tabelle = pd.read_csv(split_csv)
    # Ueber die ids gehen, nicht ueber Positionen: torres_train.fasta
    # hat 19 670 Sequenzen, der Split nur 19 384, 286 sind beim
    # Clustern weggefallen.
    gesucht = set(tabelle.loc[tabelle["split"] == split, "id"])
    if not gesucht:
        raise ValueError(
            f"Split {split!r} ist leer. Vorhanden: "
            f"{sorted(tabelle['split'].unique())}"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    gefunden: set[str] = set()
    with alle_fasta.open(encoding="utf-8") as quelle, \
            out.open("w", encoding="utf-8") as ziel:
        kennung: str | None = None
        teile: list[str] = []

        def schreibe() -> None:
            if kennung in gesucht and teile:
                ziel.write(f">{kennung}\n{''.join(teile)}\n")
                gefunden.add(kennung)

        for zeile in quelle:
            zeile = zeile.strip()
            if not zeile:
                continue
            if zeile.startswith(">"):
                schreibe()
                kennung, teile = zeile[1:].strip(), []
            else:
                teile.append(zeile)
        schreibe()

    fehlend = gesucht - gefunden
    if fehlend:
        raise ValueError(
            f"{len(fehlend)} ids aus Split {split!r} fehlen in "
            f"{alle_fasta.name}, "
            f"z.B. {sorted(fehlend)[:5]}"
        )
    print(f"[split] {split}: {len(gefunden)} Sequenzen -> {out}")
    return out
