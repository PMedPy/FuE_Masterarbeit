"""precomputed: Scorer, die fertige Zahlen aus einer CSV lesen.

    CsvScorer    Basisklasse: CSV statt CLI
    AniaScorer   Ausgaben des ANIA-Webtools

Ein CsvScorer ruft kein Werkzeug auf, sondern haengt Zahlen, die
woanders berechnet wurden, an die richtigen Sequenzen: ein Webformular,
ein Lauf auf einer anderen Maschine oder auch eine Handauswertung.

ANIA laeuft deshalb ueber das Webformular: lokal braucht es drei
Conda-Umgebungen, davon eine mit R. ACHTUNG: das Formular nimmt
hoechstens 5 000 Sequenzen je Upload und lehnt groessere Dateien nicht
ab, sondern nimmt stillschweigend die ersten 5 000. Deshalb eine CSV
je Set.

Gecacht wird hier nichts, das macht der Evaluator ueber den fingerprint.
Weil der den Inhaltshash enthaelt, macht eine zusaetzliche CSV den Cache
von selbst ungueltig, niemand muss etwas loeschen.
"""


# === 0 Importe ===

# Extern:
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

# Aus Projekt:
from aguirre.evaluation import Scorer, geometrisches_mittel

# ANIAs drei Zielspezies, als Kuerzel fuer die Spaltennamen.
# Reihenfolge bestimmt die Spaltenreihenfolge und die Achse des
# geometrischen Mittels.
ANIA_SPEZIES: dict[str, str] = {
    "ec": "coli",          # Escherichia coli
    "sa": "aureus",        # Staphylococcus aureus
    "pa": "aeruginosa",    # Pseudomonas aeruginosa
}


# === 1 Basisklasse ===

class CsvScorer(Scorer, ABC):
    """Liest Scores aus einer oder mehreren CSVs, statt sie
    zu berechnen.

    Template-Method: Dateien finden, Inhaltshash bilden, einlesen,
    zusammenhaengen, ueber die Sequenz nachschlagen, Eingabereihenfolge
    wiederherstellen. Abstrakt bleibt nur aufbereiten().

    Args:
        pfade: eine CSV, mehrere CSVs oder ein Verzeichnis (dann greift
        muster). muster: Glob fuer den Verzeichnisfall.

    Raises:
        FileNotFoundError: wenn keine Datei gefunden wurde.
        Begruendung steht
            in der Meldung.
    """

    def __init__(
        self,
        pfade: Path | Sequence[Path],
        muster: str = "*.csv",
    ) -> None:
        if isinstance(pfade, (str, Path)) and Path(pfade).is_dir():
            gefunden = sorted(Path(pfade).glob(muster))
        elif isinstance(pfade, (str, Path)):
            gefunden = [Path(pfade)]
        else:
            gefunden = sorted(Path(p) for p in pfade)

        fehlend = [p for p in gefunden if not p.is_file()]
        if fehlend:
            raise FileNotFoundError(f"Nicht vorhanden: {fehlend}")
        if not gefunden:
            raise FileNotFoundError(
                f"Keine Datei zu {pfade} (Muster {muster!r}). "
                f"Ohne Datei liefert dieser Scorer nur NaN, und das sieht in "
                f"der Tabelle aus wie ein Befund statt wie ein Versehen."
            )
        self.pfade = gefunden

    # --- Cache-Identitaet ---
    @property
    def inhaltshash(self) -> str:
        """sha256 ueber die Dateiinhalte, sortiert nicht ueber
        die mtime.

        Die mtime aendert sich beim blossen Kopieren und aendert sich
        nicht, wenn jemand mit gleichem Zeitstempel ueberschreibt.
        Sortiert ueber die Einzelhashes, damit die Glob-Reihenfolge
        keine Rolle spielt.
        """
        einzeln = sorted(
            hashlib.sha256(p.read_bytes()).hexdigest() for p in self.pfade
        )
        return hashlib.sha256("".join(einzeln).encode()).hexdigest()[:12]

    # --- Vertrag ---
    @abstractmethod
    def aufbereiten(self, roh: pd.DataFrame) -> pd.DataFrame:
        """Rohe CSV -> DataFrame mit Index = Sequenz und
        genau self.columns.
        """

    def score(self, sequences: Sequence[str]) -> pd.DataFrame:
        """Schlaegt jede Sequenz in den CSVs nach.

        Returns:
            pd.DataFrame: len(sequences) Zeilen in Eingabereihenfolge.
            Sequenzen, die in keiner CSV stehen, ergeben eine NaN-Zeile.
        """
        roh = pd.concat([pd.read_csv(p)
                        for p in self.pfade], ignore_index=True)
        tabelle = self.aufbereiten(roh)

        # Ueber ein dict nachschlagen, nicht ueber pd.merge: merge
        # auf Duplikaten in `sequences` vervielfacht Zeilen und
        # bricht den Scorer-Vertrag (len(out) == len(sequences)).
        # reindex dupliziert Mehrfachvorkommen korrekt und setzt NaN
        # fuer Unbekanntes.
        doppelt = int(tabelle.index.duplicated().sum())
        if doppelt:
            # Dieselbe Sequenz in zwei CSVs ist der Normalfall:
            # test_amps und sein permutierter Boden teilen sich z.B.
            # das 1-mer. ANIA ist deterministisch, die Werte sind
            # also gleich.
            print(f"[{self.name}] {doppelt} Sequenzen in mehreren CSVs, "
                  f"erste behalten.")
            tabelle = tabelle[~tabelle.index.duplicated(keep="first")]

        angefragt = pd.Index([str(s).strip().upper() for s in sequences])
        treffer = int(angefragt.isin(tabelle.index).sum())
        print(f"[{self.name}] {treffer} von {len(angefragt)} Sequenzen in "
              f"{len(self.pfade)} CSV(s) gefunden.")

        werte = tabelle.reindex(angefragt)[list(self.columns)]
        return werte.reset_index(drop=True)


# === 2 ANIA ===

class AniaScorer(CsvScorer):
    """MIC-Vorhersagen des ANIA-Webtools fuer drei Spezies.

    Erwartete Kopfzeile:

        ID,Sequence,Sequence Length,E. coli,S. aureus,P. aeruginosa

    Spezies werden ueber Teilstrings zugeordnet (coli, aureus,
    aeruginosa), damit kleine Formatwechsel nichts brechen -> passt es
    nicht, bricht es ab.

    ANIA gibt log10(MIC) aus, nicht MIC. Die Spaltenkoepfe
    verschweigen das. log_basis transformiert zurueck, Ergebnis ist
    µmol/L und damit direkt vergleichbar mit mic_apex und Torres'
    64er-Schwelle. Dass die Basis 10 ist und nicht e ist in
    extern/tool_val.ergaenze_ania geprueft.

    Zwei Aggregate sind absichtlich wie bei APEX definiert, dafuer
    geometrisches_mittel() aus evaluation.py, nicht neu geschrieben:

        mic_ania        arithmetisch, fuer Torres' 64er-Schwelle
        mic_ania_geom   geometrisch, denn MIC wird in Zweierverduennungen
                        gemessen und lebt auf einer Log-Skala

    Args:
        pfade: CSVs oder ein Verzeichnis mit den Antworten des Webtools.
        muster: Glob fuer den Verzeichnisfall.
        log_basis: Basis der Ruecktransformation. None nimmt die Spalten
            unveraendert -> Steht im fingerprint, weil es die
            Zahlen aendert.
    """

    name = "ania"
    columns = ["mic_ania", "mic_ania_geom",
               "mic_ania__ec", "mic_ania__sa", "mic_ania__pa"]

    def __init__(
        self,
        pfade: Path | Sequence[Path],
        muster: str = "panel_ania_preds_*.csv",
        log_basis: float | None = 10.0,
    ) -> None:
        super().__init__(pfade, muster=muster)
        self.log_basis = log_basis

    @property
    def fingerprint(self) -> str:
        basis = "roh" if self.log_basis is None else f"b{self.log_basis:g}"
        return f"{self.name}__{len(self.pfade)}csv__{basis}__{self.inhaltshash}"

    def aufbereiten(self, roh: pd.DataFrame) -> pd.DataFrame:
        treffer = [c for c in roh.columns if c.strip().lower() == "sequence"]
        if len(treffer) != 1:
            raise KeyError(
                f"Keine eindeutige Sequenzspalte. Gefunden: "
                f"{list(roh.columns)}"
            )
        seq_spalte = treffer[0]

        spalten: dict[str, str] = {}
        for kurz, muster in ANIA_SPEZIES.items():
            passend = [c for c in roh.columns
                       if muster in c.lower() and c != seq_spalte]
            if len(passend) != 1:
                raise KeyError(
                    f"Fuer {muster!r} nicht genau eine Spalte gefunden, "
                    f"sondern {passend}. Spalten: {list(roh.columns)}"
                )
            spalten[kurz] = passend[0]

        aus = pd.DataFrame(index=pd.Index(
            roh[seq_spalte].astype(str).str.strip().str.upper(), name="sequence"
        ))
        for kurz, quelle in spalten.items():
            werte = pd.to_numeric(roh[quelle], errors="coerce").to_numpy(float)
            if self.log_basis is not None:
                werte = self.log_basis ** werte
            aus[f"mic_ania__{kurz}"] = werte

        je_spezies = aus[[f"mic_ania__{k}" for k in ANIA_SPEZIES]].to_numpy(
            float)
        aus["mic_ania"] = je_spezies.mean(axis=1)
        aus["mic_ania_geom"] = geometrisches_mittel(je_spezies, axis=1)
        return aus[list(self.columns)]
