"""report.py -- Tabellen und Plots eines Panel-Runs.

Bezugsgroesse ist die ungefilterte Rohmenge. Hier wird nichts verworfen:
Wer erst filtert und dann zaehlt, wie viele der Uebrigen das Panel als AMP
erkennt, misst, was die Filter moegen, nicht, was das Modell kann.

Alle Tabellen haben Sets als Zeilen. Ein Torres-vs-Aguirre-Run hat:

    torres, aguirre_small, aguirre_big      die Kandidaten
    train_amps                              Decke (echte, validierte AMPs)
    uniprot                                 Boden (Spezifitaetskontrolle)
    random_len                              Boden (Nullmodell, laengenangepasst)
    shuffled                                Komposition ohne Ordnung

Groessenordnung aus Beierle et al. 2026 (4-Tool-Panel, Einstimmigkeit):
echte AMPs 77,8 %, generative Modelle 62-67 %, UniProt 0,79 %.
Die Decke liegt klar unter 100 %, deshalb bekommt jede Rate zusaetzlich die Spalte
"Anteil der Decke" = eigene Rate / train_amps-Rate.

Alles wird aus der gespeicherten Score-Tabelle erzeugt
(scores.parquet eines Eval-Laufs), nie direkt aus den Scorern.
Nur so ist ein Plot ohne Neuberechnung reproduzierbar. Dieses Modul liest die Tabelle NICHT selbst:
es bekommt fertige SequenceSets. Wer sie laedt, entscheidet das aufrufende Skript.

Die Festlegungen dieses Moduls stehen als Konstanten unten, jeweils mit ihrer Begruendung:
SPALTEN (alle Spaltennamen an einer Stelle), DECKE (Nenner fuer "Anteil der Decke"),
BOEDEN (Spezifitaetskontrollen). Alle drei sind zugleich Parameter jeder Tabellenfunktion, also pro Lauf aenderbar.

Kandidatensets sind OPTIONAL -> fehlt eines (z.B. die noch nicht entdoppelte Torres-Referenz),
fehlt nur seine Zeile. Fehlende BASELINES dagegen lehnt build_report ab: ohne Decke ist T2 nicht interpretierbar.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# _slug und _gruppenfarben sind in evaluation mit Unterstrich als privat markiert.
# Hier wird bewusst importiert statt kopiert:
# Dateinamen und Gruppenfarben muessen zu den bestehenden zwoelf Laeufen passen
# und zwei Kopien derselben Farbzuordnung laufen frueher oder spaeter auseinander.
from aguirre.evaluation import (
    CompositionComparison,
    PositionalComparison,
    SequenceSet,
    _gruppenfarben,
    _slug,
    build_stem,
    cfg,
    cliffs_delta,
    cliffs_label,
    mann_whitney,
)
from aguirre.panel.external import (
    AMPlifyScorer,
    AntiBP3Kopf,
    HemoPIScorer,
    MacrelRohScorer,
    MacrelScorer,
)
from aguirre.panel.aggregate import (
    AgreementMatrix,
    VoteRule,
    bh_correct,
    cohens_kappa,
    wilson_interval,
)

# ---------------------------------------------------------------------------
# Spaltenregistry -- die einzige Stelle, an der Spaltennamen stehen
# ---------------------------------------------------------------------------
#
# Es gibt zwei Namensschemata: die Namen aus evaluation.py und das Schema <tool>_<groesse>,
# an dem der Merge der beiden Eval-Haelften haengt.
# Intern gelten die Namen aus evaluation.py, denn ein Rename dort macht jeden Score-Cache ungueltig
# (Evaluator._load_cache prueft scorer.columns gegen die Cache-Header; APEX und ProGen2 wuerden komplett neu rechnen).
# Umbenannt wird deshalb erst beim Schreiben der scores.parquet.
#
# Auf das andere Schema umstellen heisst, hier
#     SPALTEN = SPALTEN_SPEC
# zuzuweisen, keine Funktion unten muss angefasst werden.

SPALTEN: dict[str, tuple[str, ...] | str] = {
    "vote":         ("p_macrel", "p_amplify", "p_antibp3"),
    "gram":         "gram_antibp3",
    # Die drei Einzelkoepfe von AntiBP3 (2026-12-01).
    # Sie stehen im Cache, damit die Gram-Regel spaeter ohne Neuberechnung aenderbar ist:
    # eine Spalte NACHTRAEGLICH hinzuzufuegen kostet 150 000 Tool-Aufrufe, eine wegzunehmen kostet nichts.
    "antibp3_koepfe": ("p_antibp3__gp", "p_antibp3__gn", "p_antibp3__gv"),
    # Confounder, nicht Messgroesse: unter 16 Resten ueberlappen AntiBP3s terminale Fenster
    # und die mittleren Reste gehen DOPPELT in die Eingabe. Betrifft 39,2 % der generierten Sequenzen,
    # ohne Hinweis im Score. In keiner T-Tabelle ausgewertet; eine Schichtung danach fehlt.
    "overlap":      "flag_antibp3_overlap",
    "apex_mittel":  "mic_apex",
    "apex_geom":    "mic_apex_geom",
    "ania":         ("mic_ania",),
    "ppl":          "ppl_progen2",
    "pppl":         "pppl_esm2",
    "shuffle_logR": "logR_shuffle",
    "shuffle_p":    "p_shuffle",
    "lowcomplex":   "flag_lowcomplex",
    "entropie":     "aa_entropy",
    "id_train":     "max_ident_train",
    "id_bekannt":   "max_ident_bekannt",
    "hemo":         ("p_hemo_hemopi", "p_hemo_macrel"),
}

SPALTEN_SPEC: dict[str, tuple[str, ...] | str] = {
    "vote":         ("macrel_p", "amplify_p", "antibp3_p"),
    "gram":         "antibp3_gram",
    # Fuer diese beiden gibt es im anderen Schema keine Namen, deshalb hier dieselben wie oben.
    "antibp3_koepfe": ("p_antibp3__gp", "p_antibp3__gn", "p_antibp3__gv"),
    "overlap":      "flag_antibp3_overlap",
    "apex_mittel":  "apex_mic_mean",
    "apex_geom":    "apex_mic_geom",
    "ania":         ("ania_mic_ec", "ania_mic_pa", "ania_mic_sa"),
    "ppl":          "progen2_ppl",
    "pppl":         "esm150_pppl",
    "shuffle_logR": "shuffle_logR",
    "shuffle_p":    "shuffle_p",
    "lowcomplex":   "lowcomplex_flag",
    "entropie":     "aa_entropy",
    "id_train":     "id_max_train",
    "id_bekannt":   "id_max_known",
    "hemo":         ("hemopi_p", "macrel_hemo_p"),
}

# Registry der ABWEICHENDEN Macrel-Variante.
#
# Es gibt nur EINEN Lauf. Er hat zwei Macrel-Spalten, und die beiden sind
# nicht gleichberechtigt:
#
#   SPALTEN      p_macrel      Macrel, wie es trainiert und publiziert ist:
#                              das Werkzeug entfernt ein fuehrendes Methionin
#                              selbst. DIE HAUPTZAHL, Grundlage von is_amp.
#   SPALTEN_ROH  p_macrel_roh  Macrel auf der Sequenz wie erzeugt, samt M,
#                              erreicht ueber das vorangestellte zweite M
#                              (MacrelRohScorer). DIE ABWEICHUNG: Macrels
#                              Merkmale sind auf gekuerzten Sequenzen
#                              trainiert, ein fuehrendes M liegt also
#                              ausserhalb der Trainingsverteilung.
#
# Die Spalte wird gerechnet, um die Abweichung zu BEZIFFERN, nicht um sie zur
# Grundlage zu machen: T8 stellt beide gegeneinander. Gemessen ist der
# Unterschied klein (Median +0,028, p = 0,15 auf 24 Paaren; in den Sets des
# Endlaufs 0,2 bis 0,3 Prozentpunkte bei kappa 0,98).
#
# Aus SPALTEN abgeleitet und nicht abgeschrieben, damit eine spaeter
# ergaenzte Spalte in beiden Varianten auftaucht.
#
# Warum beide Eintraege getauscht werden, aus verschiedenen Gruenden:
# Eine fehlende VOTE-Spalte lehnt VoteRule laut ab, da faellt eine vergessene
# Umstellung sofort auf. Eine fehlende HEMO-Spalte liefert ueber _spalte()
# stillschweigend NaN, absichtlich, weil ein Lauf ohne ANIA ein gueltiger
# Lauf ist. Mit dieser Registry waere Macrels Haemolyse-Spalte damit ohne
# Fehlermeldung leer, und T6 wuerde eine Rate ueber nichts berichten.
SPALTEN_ROH: dict[str, tuple[str, ...] | str] = {
    **SPALTEN,
    "vote": ("p_macrel_roh", "p_amplify", "p_antibp3"),
    "hemo": ("p_hemo_hemopi", "p_hemo_macrel_roh"),
}


def spalten_flach(
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
) -> list[str]:
    """Alle Score-Spalten der Registry als flache Liste, Reihenfolge stabil."""
    reg = SPALTEN if registry is None else registry
    flach: list[str] = []
    for wert in reg.values():
        flach.extend([wert] if isinstance(wert, str) else list(wert))
    return flach


# ---------------------------------------------------------------------------
# Rollen der Sets
# ---------------------------------------------------------------------------

# Nenner fuer "Anteil der Decke". Der Holdout-Split (split == "test" in
# split_t075.csv, bei 0,75 Identitaet geclustert) statt des Trainingssets:
# Diese AMPs hat das Modell nie gesehen, eine hohe Panelrate dort laesst sich
# also nicht mit Memorisierung wegerklaeren. Als Parameter in jeder Funktion.
DECKE = "test_amps"

# Spezifitaetskontrollen. Jede beantwortet eine andere billige Erklaerung fuer ein gutes Ergebnis:
# uniprot "sagt das Panel zu jedem Protein ja?", random_len "reicht die richtige Laenge?",
# shuffled "liest es ueberhaupt die Reihenfolge, oder nur die Komposition?".
BOEDEN: tuple[str, ...] = ("uniprot", "random_len", "shuffled")

REFERENZ_PAARE = (
    ("aguirre_small", "torres"),
    ("aguirre_big", "torres"),
    ("aguirre_big", "aguirre_small"),
)


def linienstil(set_name: str, decke: str = DECKE) -> str:
    """Linienart nach Rolle des Sets: Kandidat, Boden oder Decke.

    cfg.plot_farben hat sechs Farben, das Panel sieben Sets, eine Farbe
    wiederholt sich zwangslaeufig. Die Linienart traegt die Unterscheidung,
    damit in P1 und P2 trotzdem sieben Kurven lesbar bleiben.
    """
    if set_name == decke:
        return ":"
    if set_name in BOEDEN:
        return "--"
    return "-"


def _kurz(spalte: str) -> str:
    """Spaltenname ohne p_-Praefix bzw. _p-Suffix, fuer Tabellenkoepfe.

    Funktioniert fuer beide Schemata: "p_macrel" und "macrel_p" werden beide zu "macrel".
    Dadurch heissen die kappa-Spalten in T3 gleich, egal welche Registry aktiv ist.
    """
    if spalte.startswith("p_"):
        return spalte[2:]
    if spalte.endswith("_p"):
        return spalte[:-2]
    return spalte


# Torres' Selektionsschwelle in µmol/L. Dieselbe Zahl steckt als Default in
# MICFilter und in APEXScorer.inaktiv_schwelle.
# Hier nur fuer die Spalte "% mit mittlerer MIC <= 64" in T4.
MIC_SCHWELLE = 64.0

# Schwelle, ab der ein Haemolyse-Score als "haemolytisch" zaehlt (T6).
# 0,46 ist der publizierte Arbeitspunkt von HemoPI2 fuer sein RF-Modell und
# wird aus dem Scorer gelesen, nicht abgeschrieben. Dieselbe Begruendung wie beim AMP-Vote:
# ein Vote braucht einen Klassifikator mit bekannter Kennlinie, nicht eine selbst gewaehlte Schwelle.
#
# Sie gilt auch fuer p_hemo_macrel, obwohl Macrel seine eigene Hemo/NonHemo-Entscheidung bei 0,5 faellt.
# Die Rate hier kann dadurch von Macrels eigenem Label abweichen.
# Das ist gewollt und dasselbe Prinzip wie bei is_AMP:
# die Ja/Nein-Entscheidung faellt zentral und mit EINER Schwelle,
# nicht je Tool mit seiner eigenen, sonst sind die beiden Anteile nicht vergleichbar und
# kappa_hemo misst Schwellenunterschiede statt Uneinigkeit.
HEMO_SCHWELLE = HemoPIScorer.TOOL_SCHWELLE

# Novelty-Schwellen aus Torres' Kriterien (T6).
NOVELTY_SCHWELLEN = (0.60, 0.40)

# Signifikanzniveau fuer "% mit p_shuffle < 0,05" in T5.
SHUFFLE_ALPHA = 0.05


def _rolle(name: str, decke: str = DECKE) -> str:
    """Decke, Boden oder Kandidat -- als Spalte in jeder Tabelle.

    Macht die Rolle explizit, statt sie im Setnamen zu verstecken.
    "Anteil der Decke" ist in der Deckenzeile definitionsgemaess 1.
    """
    if name == decke:
        return "Decke"
    if name in BOEDEN:
        return "Boden"
    return "Kandidat"


# Laengengates der Fremdtools, Spalte -> {"min_len": int|None, "max_len": int|None}.
#
# Die Werte werden NICHT hier gepflegt, sondern aus den Scorern gelesen:
# Sie hier abzuschreiben waere eine zweite Wahrheit, die beim naechsten Toolwechsel auseinanderlaeuft.
# Alle Grenzen sind Klassenattribute, es wird also nichts instanziiert.
# Herkunft und Begruendung jeder Zahl stehen bei den Scorern in external.py, als Kommentar an min_len/max_len.
#
# Die Gates sind NICHT ineinander enthalten:
# das effektive n des Panels ist die Schnittmenge aller Vote-Tools, nicht die Setgroesse
# und die ausgeschlossenen Sequenzen sind nicht zufaellig, sondern die kuerzesten und
# die laengsten. gate_gruende() im Scorer liefert die Aufschluesselung.
#
# Der Grund "nicht-kanonisch" kann hier nicht auftreten:
# SequenceSet.__post_init__ lehnt Sequenzen mit Zeichen ausserhalb cfg.AS_alphabet schon beim Bauen ab.
# Was ANIA verwirft (BJOUXZ), kommt also gar nicht erst in ein Set, sofern AS_alphabet die 20 Standard-AS sind.
GATES: dict[str, dict[str, int | None]] = {
    "p_macrel":      {"min_len": MacrelScorer.min_len,
                      "max_len": MacrelScorer.max_len},
    "p_amplify":     {"min_len": AMPlifyScorer.min_len,
                      "max_len": AMPlifyScorer.max_len},
    "p_antibp3":     {"min_len": AntiBP3Kopf.min_len,
                      "max_len": AntiBP3Kopf.max_len},
    "p_hemo_hemopi": {"min_len": HemoPIScorer.min_len,
                      "max_len": HemoPIScorer.max_len},
    "p_hemo_macrel": {"min_len": MacrelScorer.min_len,
                      "max_len": MacrelScorer.max_len},
    # Abweichende Variante, siehe SPALTEN_ROH. Gleiche Grenzen wie Macrel,
    # aber die
    # Schluessel muessen existieren, sonst fehlen T1 die Grund-Spalten.
    "p_macrel_roh": {"min_len": MacrelRohScorer.min_len,
                     "max_len": MacrelRohScorer.max_len},
    "p_hemo_macrel_roh": {"min_len": MacrelRohScorer.min_len,
                          "max_len": MacrelRohScorer.max_len},
}


def _verteilung(werte: pd.Series, praefix: str) -> dict:
    """Median, IQR und n einer Metrik. NaN zaehlt nicht in den Nenner.

    IQR als q1/q3 statt als eine Zahl: die Spannweite allein verschweigt,
    ob die Verteilung nach oben oder unten schief liegt und bei MIC ist genau  das die interessante Richtung.
    """
    gueltig = werte.dropna()
    n = len(gueltig)
    return {
        f"n_{praefix}": n,
        f"median_{praefix}": float(gueltig.median()) if n else np.nan,
        f"q1_{praefix}": float(gueltig.quantile(0.25)) if n else np.nan,
        f"q3_{praefix}": float(gueltig.quantile(0.75)) if n else np.nan,
    }


def _prozent(maske: pd.Series, bewertbar: pd.Series) -> float:
    """Anteil in Prozent. Nenner sind die BEWERTBAREN Zeilen, nicht alle.

    Sonst sinkt jeder Anteil mit der Coverage, und ein Tool,
    dass die Haelfte der Sequenzen nicht annehmen konnte, sieht aus wie eines,
    dass sie abgelehnt hat.
    """
    n = int(bewertbar.sum())
    if not n:
        return np.nan
    return 100.0 * float((maske & bewertbar).sum()) / n


def _spalte(s: SequenceSet, name: str) -> pd.Series:
    """Spalte als float, oder eine reine NaN-Spalte, wenn sie fehlt.

    Fehlende Score-Spalten brechen eine Tabelle nicht ab,
    anders als fehlende Vote-Spalten, die VoteRule ablehnt.
    Begruendung: ein Lauf ohne ANIA oder ohne id_max_train ist ein gueltiger Lauf mit weniger Spalten,
    ein Vote ueber zwei statt drei Tools ist eine andere Groesse.
    """
    if name in s.data.columns:
        return s.data[name].astype(float)
    return pd.Series(np.nan, index=s.data.index, dtype=float)


def panel_stem(sets: Iterable[str], datum: date | None = None) -> str:
    """Gemeinsamer Dateinamen-Stamm eines Panel-Laufs.

    Benutzt build_stem aus evaluation, damit die Dateien neben den bisherigen
    zwoelf Laeufen chronologisch einsortieren und gleich aussehen.
    """
    return build_stem("panel", sets, datum=datum)


@dataclass
class PanelReport:
    """Ergebnis eines Panel-Runs: benannte Tabellen plus benannte Figures.

    Analog zu ComparisonResult in evaluation.py, damit sich beide gleich speichern lassen.

    Attributes:
        tabellen: {"T2_panel": DataFrame, ...}
        figures: {"P5_shuffle": Figure, ...}
        manifest: Checkpoints, Sampler-Settings, Seeds, Toolversionen,
            Set-Groessen, Datum, Git-Commit. Ohne das ist ein Run nicht
            reproduzierbar.
    """

    tabellen: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, plt.Figure] = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)
    stem: str = "panel"

    def save(
        self,
        out_dir: Path,
        stem: str | None = None,
        dpi: int | None = None,
        pdf: bool = True,
        close: bool = True,
    ) -> list[Path]:
        """Tabellen als CSV, Figures als PNG + PDF, Manifest als JSON.

        Dateinamen folgen build_stem aus evaluation.py,
        damit die Dateien neben den bisherigen Laeufen einsortieren:
        <stem>__<name>.<endung>.
        Die Suffix-Konvention mit doppeltem Unterstrich ist dieselbe wie in ComparisonResult.save.

        Args:
            out_dir: Zielordner, wird angelegt. Fuer Eval-Laeufe cfg-seitig
                RESULTS_DIR -- NICHT runs/, dort liegen die Trainingslaeufe.
            stem: ueberschreibt self.stem, falls gesetzt.
            dpi: Aufloesung der PNGs. None -> cfg.plot_dpi.
            pdf: zusaetzlich als PDF speichern.
                PDF ist vektoriell und bleibt beim Skalieren scharf, ein PNG nicht.
            close: Figures nach dem Speichern schliessen.
                Sonst bleiben bei sieben Sets alle Figures im Speicher.

        Returns:
            Liste der geschriebenen Pfade.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamm = stem or self.stem
        dpi = cfg.plot_dpi if dpi is None else dpi
        geschrieben: list[Path] = []

        for name, tab in self.tabellen.items():
            pfad = out_dir / f"{stamm}__{_slug(name)}.csv"
            tab.to_csv(pfad, index=False)
            geschrieben.append(pfad)

        for name, fig in self.figures.items():
            basis = out_dir / f"{stamm}__{_slug(name)}"
            fig.savefig(basis.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
            geschrieben.append(basis.with_suffix(".png"))
            if pdf:
                fig.savefig(basis.with_suffix(".pdf"), bbox_inches="tight")
                geschrieben.append(basis.with_suffix(".pdf"))
            if close:
                plt.close(fig)

        # default=str, damit Path und date nicht am JSON-Encoder scheitern.
        # Ohne das faellt der Lauf erst nach allen Tabellen um.
        pfad = out_dir / f"{stamm}__manifest.json"
        pfad.write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        geschrieben.append(pfad)
        return geschrieben


# ---------------------------------------------------------------------------
# 1. Tabellen
# ---------------------------------------------------------------------------

def tabelle_t1_sets(
    sets: Mapping[str, SequenceSet],
    train_sequences: Iterable[str] | None = None,
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
    gates: Mapping[str, Mapping[str, int | None]] | None = None,
    decke: str = DECKE,
) -> pd.DataFrame:
    """T1: Set-Uebersicht und Coverage.

    n, n unique, % Duplikate, % exakt im Trainingsset, Laenge (Median, IQR,
    min, max), und pro Scorer die Zahl der NaN mit Grund (zu kurz / zu lang / nicht-kanonisch / nicht in CSV).

    Args:
        sets: die Sets des Laufs, Name -> SequenceSet.
        train_sequences: Trainingssequenzen des MODELLS fuer die Spalte:
            "% exakt im Trainingsset". None -> Spalte bleibt NaN.
            Bewusst ein eigener Parameter und nicht sets["train_amps"]:
            seit die Decke der Holdout-Split ist,
            muss das Trainingsset gar nicht mehr unter den bewerteten Sets sein.
        registry: Spaltenregistry, None -> SPALTEN.
        gates: Laengengates je Spalte fuer die Aufschluesselung der NaN,
            None -> GATES (leer, siehe dort). Ohne Gates nur Zahl und Anteil.
        decke: Name des Deckensets, nur fuer die Rollenspalte.

    Returns:
        Eine Zeile je Set. Coverage-Spalten heissen cov_<tool> (Prozent bewertbar) und nan_<tool> (absolute Zahl).
    """
    reg = SPALTEN if registry is None else registry
    tore = GATES if gates is None else gates
    train = set(train_sequences) if train_sequences is not None else None

    # Nur Spalten, die in mindestens einem Set vorkommen.
    # Ein Lauf ohne ANIA soll keine leeren ANIA-Spalten in der Tabelle haben.
    score_spalten = [
        c for c in spalten_flach(reg)
        if any(c in s.data.columns for s in sets.values())
    ]

    zeilen: list[dict] = []
    for name, s in sets.items():
        d = s.data
        n = len(d)
        n_uniq = int(d["sequence"].nunique()) if n else 0
        laenge = d["length"]

        zeile: dict = {
            "set": name,
            "rolle": _rolle(name, decke),
            "n": n,
            "n_unique": n_uniq,
            "dupl_prozent": 100.0 * (n - n_uniq) / n if n else np.nan,
            "in_train_prozent": (
                100.0 * float(d["sequence"].isin(train).mean())
                if train is not None and n else np.nan
            ),
            "len_median": float(laenge.median()) if n else np.nan,
            "len_q1": float(laenge.quantile(0.25)) if n else np.nan,
            "len_q3": float(laenge.quantile(0.75)) if n else np.nan,
            "len_min": int(laenge.min()) if n else np.nan,
            "len_max": int(laenge.max()) if n else np.nan,
        }

        for c in score_spalten:
            kurz = _kurz(c)
            if c not in d.columns or not n:
                zeile[f"cov_{kurz}"] = np.nan
                zeile[f"nan_{kurz}"] = np.nan
                continue
            fehlend = int(d[c].isna().sum())
            zeile[f"cov_{kurz}"] = 100.0 * (n - fehlend) / n
            zeile[f"nan_{kurz}"] = fehlend

            tor = tore.get(c)
            if tor is None:
                continue
            # Aufschluesselung nur ueber die tatsaechlich fehlenden Zeilen --
            # eine zu kurze Sequenz, die trotzdem einen Score hat, ist kein
            # Coverage-Verlust und gehoert hier nicht gezaehlt.
            fehlt_maske = d[c].isna()
            min_len, max_len = tor.get("min_len"), tor.get("max_len")
            kurz_n = int((fehlt_maske & (laenge < min_len)).sum()) if min_len else 0
            lang_n = int((fehlt_maske & (laenge > max_len)).sum()) if max_len else 0
            zeile[f"nan_kurz_{kurz}"] = kurz_n
            zeile[f"nan_lang_{kurz}"] = lang_n
            zeile[f"nan_sonstig_{kurz}"] = fehlend - kurz_n - lang_n

        zeilen.append(zeile)

    return pd.DataFrame(zeilen)


def tabelle_t2_panel(
    sets: Mapping[str, SequenceSet],
    regel: VoteRule | None = None,
    decke: str = DECKE,
) -> pd.DataFrame:
    """T2: Die Kernaussage.

    Pro Set: % positiv je Tool bei der Schwelle, dann 3/3, >=2/3, >=1/3,
    jede Zahl mit Wilson-Intervall, plus "Anteil der Decke".

    Alle drei Konsensstufen werden IMMER berichtet. Der Abstand zwischen ihnen ist selbst ein Befund:
    Ein grosser Spread heisst, die Sequenzen liegen in einem Bereich,
    in dem die Tools uneinig und damit unzuverlaessig sind.

    Zwei verschiedene Nenner, und das ist Absicht:

        rate_<tool>   geteilt durch die Zahl der von DIESEM Tool bewerteten Sequenzen
                      Sonst sieht ein Tool mit schlechter Coverage kuenstlich schwach aus,
                      obwohl es nur weniger Sequenzen annehmen konnte.
        rate_<k>von<m> geteilt durch n_bewertbar, also die Zeilen mit vollstaendigem Vote.
                      Eine Konsensstufe ueber Zeilen zu zaehlen, bei denen ein Tool fehlt,
                      waere keine Rate einer Regel mehr (siehe VoteRule, nan_policy).

    Args:
        sets: die Sets des Laufs.
        regel: Vote-Regel; None -> VoteRule ueber SPALTEN["vote"].
            min_votes der Regel spielt hier KEINE Rolle:
            alle Stufen werden ohnehin berichtet, gezaehlt wird direkt ueber n_votes.
        decke: Set, durch dessen Rate normiert wird.

    Returns:
        Eine Zeile je Set. "anteil_decke_<k>von<m>" ist ein Verhaeltnis,
        keine Prozentzahl: 0,80 heisst 80 % der Deckenrate. Fehlt das Deckenset,
        bleiben diese Spalten NaN, build_report lehnt das ab.

    Raises:
        ValueError: wenn einem Set eine Vote-Spalte fehlt (ueber VoteRule).
    """
    regel = regel or VoteRule(spalten=tuple(SPALTEN["vote"]))
    m = len(regel.spalten)
    stufen = list(range(m, 0, -1))

    zeilen: dict[str, dict] = {}
    for name, s in sets.items():
        d = regel.apply(s).data
        n_votes = d["n_votes"]
        n_bewertbar = int(d["vote_complete"].sum())

        zeile: dict = {
            "set": name,
            "rolle": _rolle(name, decke),
            "n": len(d),
            "n_bewertbar": n_bewertbar,
        }

        for c in regel.spalten:
            werte = s.data[c]
            n_tool = int(werte.notna().sum())
            # Strikt groesser, wie in VoteRule -- sonst stimmen die
            # Einzelraten nicht mit dem Konsens zusammen.
            k_tool = int((werte > regel.schwelle).sum())
            zeile[f"rate_{_kurz(c)}"] = 100.0 * k_tool / n_tool if n_tool else np.nan
            zeile[f"n_{_kurz(c)}"] = n_tool

        for stufe in stufen:
            sfx = f"{stufe}von{m}"
            if n_bewertbar:
                k = int((n_votes >= stufe).sum())
                lo, hi = wilson_interval(k, n_bewertbar)
                zeile[f"rate_{sfx}"] = 100.0 * k / n_bewertbar
                zeile[f"ci_lo_{sfx}"] = 100.0 * lo
                zeile[f"ci_hi_{sfx}"] = 100.0 * hi
            else:
                zeile[f"rate_{sfx}"] = np.nan
                zeile[f"ci_lo_{sfx}"] = np.nan
                zeile[f"ci_hi_{sfx}"] = np.nan

        zeilen[name] = zeile

    tab = pd.DataFrame(list(zeilen.values()))

    for stufe in stufen:
        sfx = f"{stufe}von{m}"
        referenz = zeilen.get(decke, {}).get(f"rate_{sfx}")
        # Deckenrate 0 ergibt keine Division, sondern NaN: "unendlich mal
        # besser als die Decke" waere keine Aussage, sondern ein Artefakt.
        if referenz and not pd.isna(referenz) and referenz > 0:
            tab[f"anteil_decke_{sfx}"] = tab[f"rate_{sfx}"] / referenz
        else:
            tab[f"anteil_decke_{sfx}"] = np.nan

    return tab


def tabelle_t3_agreement(
    sets: Mapping[str, SequenceSet],
    regel: VoteRule | None = None,
    decke: str = DECKE,
) -> pd.DataFrame:
    """T3: Kappa-Matrix pro Set plus Verteilung der vote_pattern.

    Die Matrix wird zu Spalten flachgeklopft (kappa_<a>_<b>),
    weil alle Tabellen Sets als Zeilen haben. n wandert als echte Spalte mit:
    attrs ueberlebt kein to_csv, und kappa ohne n ist nicht vergleichbar.

    kappa ist NaN, wenn beide Tools in einem Set ausnahmslos gleich urteilen (entartete Randverteilungen).
    Das ist auf dem UniProt-Boden der Normalfall und heisst "nicht bestimmbar", nicht "keine Uebereinstimmung".

    Auch hier zwei Nenner, absichtlich verschieden benannt:

        muster_<bits>            Anteil an den VOLLSTAENDIGEN Votes.
                                 Dadurch passt muster_111 genau zu rate_3von3 aus T2
                                 und die Muster summieren sich auf 100 %.
        unvollstaendig_prozent   Anteil an ALLEN Zeilen des Sets.
                                 Steht bewusst ausserhalb der Musterverteilung.

    Args:
        sets: die Sets des Laufs.
        regel: Vote-Regel; None -> VoteRule ueber SPALTEN["vote"].
        decke: Name des Deckensets, nur fuer die Rollenspalte.

    Returns:
        Eine Zeile je Set.
    """
    regel = regel or VoteRule(spalten=tuple(SPALTEN["vote"]))
    spalten = list(regel.spalten)
    matrix = AgreementMatrix(spalten=regel.spalten, schwelle=regel.schwelle)

    paare = [
        (spalten[i], spalten[j])
        for i in range(len(spalten))
        for j in range(i + 1, len(spalten))
    ]
    # Alle moeglichen Muster vorgeben, auch die nie vorkommenden:
    # eine Spalte, die in einem Lauf fehlt und im naechsten da ist, macht die Tabellen,
    # sonst nicht mehr vergleichbar. Sortiert nach Stimmenzahl absteigend.
    alle_muster = sorted(
        ("".join(bits) for bits in itertools.product("01", repeat=len(spalten))),
        key=lambda muster: (-muster.count("1"), muster),
    )

    zeilen: list[dict] = []
    for name, s in sets.items():
        kappa = matrix.compute(s)
        d = regel.apply(s).data
        komplett = d["vote_complete"]

        zeile: dict = {
            "set": name,
            "rolle": _rolle(name, decke),
            "n_vollstaendig": kappa.attrs["n"],
            "n_unvollstaendig": kappa.attrs["n_unvollstaendig"],
        }
        for a, b in paare:
            zeile[f"kappa_{_kurz(a)}_{_kurz(b)}"] = float(kappa.loc[a, b])

        anteile = d.loc[komplett, "vote_pattern"].value_counts(normalize=True)
        for muster in alle_muster:
            zeile[f"muster_{muster}"] = 100.0 * float(anteile.get(muster, 0.0))
        zeile["unvollstaendig_prozent"] = (
            100.0 * float((~komplett).mean()) if len(d) else np.nan
        )

        zeilen.append(zeile)

    return pd.DataFrame(zeilen)


def tabelle_t4_aktivitaet(
    sets: Mapping[str, SequenceSet],
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
    decke: str = DECKE,
    mic_schwelle: float = MIC_SCHWELLE,
) -> pd.DataFrame:
    """T4: Aktivitaet.

    Median und IQR von mic_apex und den ANIA-Spalten, % mit mittlerer MIC <= 64 µmol/L (Torres-Schwelle)
    und Spearman rho zwischen APEX und ANIA INNERHALB jedes Sets.

    Keine Mittelung ueber Praediktoren hinweg: MIC-Modelle koennen ranken,
    absolute Werte aber nicht zuverlaessig vorhersagen.

    ACHTUNG, Torres-Falle: torres_cellbiomaterial.csv bringt elf eigene
    Erregerspalten und average_MIC mit, gerechnet von Torres mit SEINEM APEX-Lauf.
    Die duerfen hier nicht einfliessen -> "Torres' average_MIC"
    gegen das eigene mic_apex zu stellen waere genau die oben ausgeschlossene
    Mittelung ueber Praediktoren hinweg. Fuer alle Sets, Torres eingeschlossen,
    zaehlt der Wert aus dem EIGENEN APEX-Lauf.
    Torres' Spalten sind ein Abgleich (siehe 11_eval_run_torres_vs_aguirre.py), kein Panelwert.

    Args:
        sets: die Sets des Laufs.
        registry: Spaltenregistry, None -> SPALTEN.
        decke: Name des Deckensets, nur fuer die Rollenspalte.
        mic_schwelle: Grenze in µmol/L fuer die Anteilsspalte.

    Returns:
        Eine Zeile je Set. rho_apex_<ania> ist Spearman INNERHALB des Sets,
        ueber die Zeilen mit beiden Werten, nie ueber Sets hinweg.
    """
    reg = SPALTEN if registry is None else registry
    apex = str(reg["apex_mittel"])
    roh_ania = reg["ania"]
    ania_spalten = [roh_ania] if isinstance(roh_ania, str) else list(roh_ania)

    zeilen: list[dict] = []
    for name, s in sets.items():
        werte_apex = _spalte(s, apex)
        zeile: dict = {"set": name, "rolle": _rolle(name, decke)}
        zeile.update(_verteilung(werte_apex, "apex"))
        zeile[f"anteil_mic{mic_schwelle:g}_apex"] = _prozent(
            werte_apex <= mic_schwelle, werte_apex.notna()
        )

        for spalte in ania_spalten:
            werte_ania = _spalte(s, spalte)
            kurz = _kurz(spalte)
            zeile.update(_verteilung(werte_ania, kurz))
            zeile[f"anteil_mic{mic_schwelle:g}_{kurz}"] = _prozent(
                werte_ania <= mic_schwelle, werte_ania.notna()
            )

            # Spearman nur ueber Zeilen mit BEIDEN Werten. Rangbasiert,
            # weil MIC log-verteilt ist und ein Pearson-rho von den Saettigungswerten dominiert wuerde.
            paar = pd.concat([werte_apex, werte_ania], axis=1).dropna()
            genug = (
                len(paar) >= 3
                and paar.iloc[:, 0].nunique() > 1
                and paar.iloc[:, 1].nunique() > 1
            )
            if genug:
                rho, p_wert = stats.spearmanr(paar.iloc[:, 0], paar.iloc[:, 1])
                zeile[f"rho_apex_{kurz}"] = float(rho)
                zeile[f"rho_p_apex_{kurz}"] = float(p_wert)
            else:
                zeile[f"rho_apex_{kurz}"] = np.nan
                zeile[f"rho_p_apex_{kurz}"] = np.nan
            zeile[f"n_paare_apex_{kurz}"] = len(paar)

        zeilen.append(zeile)

    return pd.DataFrame(zeilen)


def tabelle_t5_plausibilitaet(
    sets: Mapping[str, SequenceSet],
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
    decke: str = DECKE,
    alpha: float = SHUFFLE_ALPHA,
) -> pd.DataFrame:
    """T5: Median ppl_progen2, pppl_esm2, logR_shuffle,
    % p_shuffle < 0,05, % flag_lowcomplex.

    Anker ist die Deckenzeile.
    Torres berichtet 17,90 generiert / 15,83 gefiltert / 17,93 Trainingsset,
    dass ist die Groessenordnung.
    pppl_esm2 ist Decoder-Diagnostik, kein Natuerlichkeitsbeleg.

    ACHTUNG, Torres-Falle: torres_cellbiomaterial.csv bringt eine eigene ppl-Spalte mit,
    die Torres selbst gerechnet hat. Sie gehoert NICHT in diese Tabelle.
    Natuerlichkeit misst hier durchgehend der EIGENE ProGen2-Lauf ueber alle Sets,
    sonst steht in der Torres-Zeile eine fremde Rechnung neben den eigenen.
    Der Abgleich der beiden Zahlen ist eine eigene Pruefung und steht in 11_eval_run_torres_vs_aguirre.py.

    Args:
        sets: die Sets des Laufs.
        registry: Spaltenregistry, None -> SPALTEN.
        decke: Name des Deckensets, nur fuer die Rollenspalte.
        alpha: Schwelle fuer "% mit p_shuffle < alpha".

    Returns:
        Eine Zeile je Set.
    """
    reg = SPALTEN if registry is None else registry
    zeilen: list[dict] = []
    for name, s in sets.items():
        ppl = _spalte(s, str(reg["ppl"]))
        pppl = _spalte(s, str(reg["pppl"]))
        logr = _spalte(s, str(reg["shuffle_logR"]))
        p_shuffle = _spalte(s, str(reg["shuffle_p"]))
        lowcomplex = _spalte(s, str(reg["lowcomplex"]))
        entropie = _spalte(s, str(reg["entropie"]))

        zeile: dict = {"set": name, "rolle": _rolle(name, decke)}
        zeile.update(_verteilung(ppl, "ppl"))
        zeile.update(_verteilung(pppl, "pppl"))
        zeile.update(_verteilung(logr, "shuffle_logR"))
        zeile.update(_verteilung(entropie, "entropie"))

        zeile[f"anteil_p_unter_{alpha:g}"] = _prozent(
            p_shuffle < alpha, p_shuffle.notna()
        )
        # flag_lowcomplex ist bool, kommt aus der Parquet-Tabelle aber als 0/1 zurueck,
        # deshalb ueber > 0.5 statt ueber == True.
        zeile["anteil_lowcomplex"] = _prozent(lowcomplex > 0.5, lowcomplex.notna())
        zeilen.append(zeile)

    return pd.DataFrame(zeilen)


def tabelle_t6_novelty_sicherheit(
    sets: Mapping[str, SequenceSet],
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
    decke: str = DECKE,
    schwellen: tuple[float, ...] = NOVELTY_SCHWELLEN,
    hemo_schwelle: float = HEMO_SCHWELLE,
) -> pd.DataFrame:
    """T6: Median ident_train und ident_bekannt, % > 0,60, % > 0,40;
    % haemolytisch nach HemoPI und Macrel plus deren Uebereinstimmung.

    Zwei Novelty-Spalten, weil sie verschiedene Fragen beantworten:
    ident_train ist die Memorisierungspruefung, ident_bekannt die Novelty-Aussage.
    Torres macht nur Zweiteres.

    KnownAMPSimilarityScorer liefert die Identitaet gegen DRAMP/DBAASP/APD3,
    TrainSimilarityScorer die gegen das eigene Trainingsset (max_ident_train).
    Laeuft einer der beiden nicht mit, bleiben seine Spalten NaN.
    Sie fallen nicht weg, damit in der Tabelle sichtbar bleibt, was fehlt.

    Die Haemolyse-Uebereinstimmung ist Cohens kappa ueber die Zeilen,
    in denen BEIDE Tools geurteilt haben. NaN heisst auch hier "nicht bestimmbar"
    auf einem Set, auf dem beide ausnahmslos "nicht haemolytisch" sagen,
    sind sie sich perfekt einig, aber kappa ist dort nicht definiert.

    Args:
        sets: die Sets des Laufs.
        registry: Spaltenregistry, None -> SPALTEN.
        decke: Name des Deckensets, nur fuer die Rollenspalte.
        schwellen: Identitaetsschwellen fuer die Anteilsspalten.
        hemo_schwelle: oberhalb dessen ein Score als haemolytisch zaehlt (strikt groesser).
            Default HEMO_SCHWELLE = HemoPI2s publizierter Arbeitspunkt 0,46.

    Returns:
        Eine Zeile je Set.
    """
    reg = SPALTEN if registry is None else registry
    roh_hemo = reg["hemo"]
    hemo_spalten = [roh_hemo] if isinstance(roh_hemo, str) else list(roh_hemo)

    zeilen: list[dict] = []
    for name, s in sets.items():
        zeile: dict = {"set": name, "rolle": _rolle(name, decke)}

        for schluessel, praefix in (
            ("id_train", "id_train"), ("id_bekannt", "id_bekannt"),
        ):
            werte = _spalte(s, str(reg[schluessel]))
            zeile.update(_verteilung(werte, praefix))
            for schwelle in schwellen:
                zeile[f"anteil_{praefix}_ueber_{schwelle:g}"] = _prozent(
                    werte > schwelle, werte.notna()
                )

        for spalte in hemo_spalten:
            werte = _spalte(s, spalte)
            kurz = _kurz(spalte)
            # Strikt groesser, wie beim AMP-Vote.
            # Zwei Konventionen im selben Bericht waere die schlechtere Variante.
            zeile[f"anteil_{kurz}"] = _prozent(werte > hemo_schwelle, werte.notna())
            zeile[f"n_{kurz}"] = int(werte.notna().sum())

        if len(hemo_spalten) == 2:
            erst = _spalte(s, hemo_spalten[0])
            zweit = _spalte(s, hemo_spalten[1])
            beide = erst.notna() & zweit.notna()
            zeile["n_hemo_paare"] = int(beide.sum())
            zeile["kappa_hemo"] = (
                cohens_kappa(
                    (erst[beide] > hemo_schwelle).to_numpy(),
                    (zweit[beide] > hemo_schwelle).to_numpy(),
                )
                if beide.any() else np.nan
            )

        zeilen.append(zeile)

    return pd.DataFrame(zeilen)


def metriken_standard(
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
) -> tuple[str, ...]:
    """Die acht Metriken, ueber die T7 standardmaessig testet.

    Als Registry-Schluessel gefuehrt, nicht als Spaltennamen -- sonst muss
    diese Liste beim Schemawechsel mitgepflegt werden.
    """
    reg = SPALTEN if registry is None else registry
    schluessel = (
        "apex_mittel", "apex_geom", "ppl", "pppl",
        "shuffle_logR", "entropie", "id_train", "id_bekannt",
    )
    return tuple(str(reg[k]) for k in schluessel if k in reg)


def tabelle_t7_tests(
    sets: Mapping[str, SequenceSet],
    metriken: Sequence[str] | None = None,
    paare: Sequence[tuple[str, str]] = REFERENZ_PAARE,
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
) -> pd.DataFrame:
    """T7: Mann-Whitney-U p, Cliffs delta mit Label, n je Gruppe, BH-q.

    Effektstaerke immer neben dem p-Wert: bei n = 50 000 ist jeder Unterschied signifikant,
    erst Cliffs delta sagt, ob er relevant ist.
    Die BH-Korrektur laeuft ueber das GANZE Gitter (Paare x Metriken), nicht pro Metrik.

    Einzige Tabelle, die NICHT Sets als Zeilen hat:
    eine Zeile ist ein Paarvergleich einer Metrik. Sets als Zeilen gibt es hier nicht,
    weil eine Zeile zwei Sets betrifft.

    Das Vorzeichen von delta sagt die Richtung: positiv heisst, set_a hat die hoeheren Werte.
    cliffs_label bewertet nur den Betrag, deshalb stehen beide Spalten nebeneinander.

    Ein Paar, dessen Set fehlt, wird uebersprungen statt den Lauf abzubrechen.
    Kandidatensets sind optional. Ein Test, der nicht laufen konnte (leere Gruppe, konstante Werte),
    bekommt NaN und zaehlt damit auch nicht in die BH-Korrektur: man korrigiert nicht gegen Tests, die es nicht gab.

    Args:
        sets: die Sets des Laufs.
        metriken: Spaltennamen. None -> metriken_standard(registry), gefiltert
            auf die Spalten, die in beiden Sets des Paares vorkommen.
        paare: zu testende Paare (set_a, set_b).
        registry: Spaltenregistry, None -> SPALTEN.

    Returns:
        Eine Zeile je (Paar, Metrik). Leer, wenn kein Paar vollstaendig ist.
    """
    reg = SPALTEN if registry is None else registry
    spalten = tuple(metriken) if metriken is not None else metriken_standard(reg)

    zeilen: list[dict] = []
    for set_a, set_b in paare:
        if set_a not in sets or set_b not in sets:
            continue
        for metrik in spalten:
            werte_a = _spalte(sets[set_a], metrik).dropna()
            werte_b = _spalte(sets[set_b], metrik).dropna()
            zeile: dict = {
                "paar": f"{set_a} vs {set_b}",
                "set_a": set_a,
                "set_b": set_b,
                "metrik": metrik,
                "n_a": len(werte_a),
                "n_b": len(werte_b),
                "median_a": float(werte_a.median()) if len(werte_a) else np.nan,
                "median_b": float(werte_b.median()) if len(werte_b) else np.nan,
            }
            try:
                u_wert, p_wert = mann_whitney(werte_a, werte_b)
                delta = cliffs_delta(werte_a, werte_b)
                zeile.update({
                    "U": u_wert,
                    "p": p_wert,
                    "delta": delta,
                    "delta_label": cliffs_label(delta),
                })
            except ValueError:
                # Leere Gruppe oder durchgehend identische Werte. Kein Test,
                # also auch kein p -- NaN statt einer erfundenen 1,0.
                zeile.update({"U": np.nan, "p": np.nan,
                              "delta": np.nan, "delta_label": ""})
            zeilen.append(zeile)

    tab = pd.DataFrame(zeilen)
    if tab.empty:
        return pd.DataFrame(columns=[
            "paar", "set_a", "set_b", "metrik", "n_a", "n_b",
            "median_a", "median_b", "U", "p", "delta", "delta_label", "q_bh",
        ])
    tab["q_bh"] = bh_correct(tab["p"].to_numpy())
    return tab


def tabelle_t8_methionin(
    sets: Mapping[str, SequenceSet],
    registry_a: Mapping[str, tuple[str, ...] | str] | None = None,
    registry_b: Mapping[str, tuple[str, ...] | str] | None = None,
    regel: VoteRule | None = None,
    hemo_schwelle: float = HEMO_SCHWELLE,
    decke: str = DECKE,
) -> pd.DataFrame | None:
    """T8: die zwei Macrel-Varianten EINES Laufs, gepaart auf derselben Sequenz.

    Es gibt keine zwei Laeufe. Es gibt einen Lauf mit zwei Macrel-Spalten,
    und die Suffixe _a und _b benennen die Varianten, nicht Laeufe:

        _a   p_macrel_roh   die ABWEICHUNG: Macrel bewertet die Sequenz wie
                            erzeugt, samt Initiator-Methionin. Erreicht
                            ueber das vorangestellte zweite M, das Macrel
                            wieder entfernt (MacrelRohScorer).
        _b   p_macrel       die HAUPTZAHL: Macrel, wie es trainiert und
                            publiziert ist -- das Werkzeug entfernt ein
                            fuehrendes Methionin selbst. Grundlage von
                            is_amp und aller uebrigen Tabellen.

    Die Reihenfolge a-vor-b ist historisch; _b ist die primaere Variante.
    Alle diff_-Spalten sind b minus a, also Hauptzahl minus Abweichung.

    Warum ueberhaupt beide: Macrels Abschneiden bedeutet, dass es bei
    M-Startern eine ANDERE Sequenz bewertet als AMPlify und AntiBP3 -- bei
    den Kandidaten betrifft das 70 bis 87 % der Zeilen. Diese Tabelle
    beziffert, was das ausmacht, damit es nicht geschaetzt werden muss. Sie
    ersetzt die Hauptzahl nicht: ein fuehrendes M liegt ausserhalb von
    Macrels Trainingsverteilung, die abweichende Spalte ist also die
    schlechter gestuetzte. Material fuer die Diskussion, nicht fuer is_amp.

    AMPlify und AntiBP3 liefern in beiden Varianten dieselben Zahlen -- sie
    sehen dieselbe Eingabe. Was hier wandert, ist ausschliesslich Macrels
    Stimme; eine Konsensstufe kippt nur, wenn Macrel kippt.

    Gepaart heisst: Nenner sind die Zeilen, in denen BEIDE Votes vollstaendig sind.
    Zwei Raten auf verschiedenen Teilmengen zu vergleichen waere ein Vergleich der Coverage, nicht der Regel.

    Beide Votes werden hier selbst gerechnet und nicht aus dem Set gelesen:
    VoteRule schreibt feste Spaltennamen (n_votes, is_amp, vote_pattern, vote_complete),
    ein zweites apply() auf demselben Set ueberschreibt also stillschweigend das Ergebnis des ersten.

    Erzeugte Spalten, je Set eine Zeile:
        n, n_paare              Setgroesse und gepaarte Zeilen
        rate_<k>von<m>_a/_b     Konsensrate je Stufe, Nenner n_paare
                                (_a abweichende Variante, _b Hauptzahl)
        diff_<k>von<m>          b minus a, in Prozentpunkten
        wechsel_prozent         Anteil Zeilen mit verschiedenem is_amp
        n_nur_a, n_nur_b        Richtung des Wechsels
        kappa_is_amp            Uebereinstimmung der beiden Urteile
        anteil_m_start          Anteil Sequenzen mit fuehrendem M
        wechsel_prozent_m       Wechselanteil unter genau diesen
        n_wechsel_ohne_m        Kontrollzahl, muss 0 sein
        rate_<tool>_a/_b        Einzelrate der Spalten, die sich unterscheiden
        diff_<tool>             b minus a, in Prozentpunkten
        median_delta_<tool>     Median der gepaarten Differenz b minus a
        anteil_<hemo>_a/_b      Haemolyse-Anteil, wenn die Registries sich auch dort unterscheiden

    n_wechsel_ohne_m prueft den Mechanismus:
    eine Sequenz ohne fuehrendes M bekommt in beiden Varianten dieselben Residuen
    vorgelegt und kann sich nicht unterscheiden -- in der einen entfernt Macrel das
    vorangestellte M, in der anderen ist keines da. Steht dort etwas anderes als 0,
    stimmt der Rueckweg nicht (Join oder vorangestelltes M), und die Tabelle sagt
    dann nichts ueber Methionin.

    Args:
        sets: die Sets des Laufs.
        registry_a: Registry der abweichenden Variante, None -> SPALTEN_ROH
            (p_macrel_roh).
        registry_b: Registry der Hauptzahl, None -> SPALTEN (p_macrel).
        regel: Vorlage fuer schwelle, min_votes und nan_policy; ihre Spalten werden ignoriert.
            Beide Varianten bekommen dieselben Werte, sonst messen die Spalten unten
            einen Schwellenunterschied.
        hemo_schwelle: Schwelle fuer die Haemolyse-Anteile, strikt groesser.
        decke: Name des Deckensets, nur fuer die Rollenspalte.

    Returns:
        Eine Zeile je Set.
        None, wenn die beiden Registries sich nirgends unterscheiden oder die
        Spalten der abweichenden Variante in keinem Set Werte haben.

    Raises:
        ValueError: wenn die Registries verschieden viele Vote-Spalten haben
            , dann sind die Konsensstufen nicht dieselbe Groesse.
    """
    reg_a = SPALTEN_ROH if registry_a is None else registry_a
    reg_b = SPALTEN if registry_b is None else registry_b
    vorlage = regel or VoteRule()

    vote_a, vote_b = tuple(reg_a["vote"]), tuple(reg_b["vote"])
    if len(vote_a) != len(vote_b):
        raise ValueError(
            f"Variante a hat {len(vote_a)} Vote-Spalten, Variante b "
            f"{len(vote_b)}. "
            f"Die Konsensstufen waeren damit verschiedene Groessen."
        )
    def _regel(spalten: tuple[str, ...]) -> VoteRule:
        return VoteRule(
            spalten=spalten,
            schwelle=vorlage.schwelle,
            min_votes=vorlage.min_votes,
            nan_policy=vorlage.nan_policy,
        )

    # Nur die Spalten, die sich zwischen den Varianten ueberhaupt unterscheiden.
    vote_paare = [(a, b) for a, b in zip(vote_a, vote_b) if a != b]
    roh_a, roh_b = reg_a["hemo"], reg_b["hemo"]
    hemo_a = [roh_a] if isinstance(roh_a, str) else list(roh_a)
    hemo_b = [roh_b] if isinstance(roh_b, str) else list(roh_b)
    hemo_paare = [(a, b) for a, b in zip(hemo_a, hemo_b) if a != b]

    # Geprueft werden die Spalten der abweichenden Variante. Die gemeinsamen
    # (p_amplify, p_antibp3) haben immer Werte und sagen hier nichts.
    eigen_a = [a for a, _ in vote_paare] + [a for a, _ in hemo_paare]
    if not eigen_a or not any(_hat_werte(sets, spalte) for spalte in eigen_a):
        return None

    regel_a, regel_b = _regel(vote_a), _regel(vote_b)
    m = len(vote_a)
    stufen = list(range(m, 0, -1))

    zeilen: list[dict] = []
    for name, s in sets.items():
        d_a = regel_a.apply(s).data
        d_b = regel_b.apply(s).data
        beide = (d_a["vote_complete"].to_numpy(dtype=bool)
                 & d_b["vote_complete"].to_numpy(dtype=bool))
        n_paare = int(beide.sum())

        zeile: dict = {
            "set": name,
            "rolle": _rolle(name, decke),
            "n": len(s.data),
            "n_paare": n_paare,
        }

        votes_a = d_a["n_votes"].to_numpy()[beide]
        votes_b = d_b["n_votes"].to_numpy()[beide]
        for stufe in stufen:
            sfx = f"{stufe}von{m}"
            if n_paare:
                zeile[f"rate_{sfx}_a"] = 100.0 * float((votes_a >= stufe).sum()) / n_paare
                zeile[f"rate_{sfx}_b"] = 100.0 * float((votes_b >= stufe).sum()) / n_paare
                zeile[f"diff_{sfx}"] = zeile[f"rate_{sfx}_b"] - zeile[f"rate_{sfx}_a"]
            else:
                zeile[f"rate_{sfx}_a"] = np.nan
                zeile[f"rate_{sfx}_b"] = np.nan
                zeile[f"diff_{sfx}"] = np.nan

        amp_a = d_a["is_amp"].to_numpy(dtype=bool)[beide]
        amp_b = d_b["is_amp"].to_numpy(dtype=bool)[beide]
        wechsel = amp_a != amp_b
        zeile["wechsel_prozent"] = 100.0 * float(wechsel.mean()) if n_paare else np.nan
        zeile["n_nur_a"] = int((amp_a & ~amp_b).sum())
        zeile["n_nur_b"] = int((~amp_a & amp_b).sum())
        zeile["kappa_is_amp"] = cohens_kappa(amp_a, amp_b) if n_paare else np.nan

        m_start = s.data["sequence"].str.startswith("M").to_numpy(dtype=bool)
        zeile["anteil_m_start"] = (
            100.0 * float(m_start.mean()) if len(s.data) else np.nan
        )
        m_paare = m_start[beide]
        zeile["wechsel_prozent_m"] = (
            100.0 * float(wechsel[m_paare].mean()) if m_paare.any() else np.nan
        )
        zeile["n_wechsel_ohne_m"] = int((wechsel & ~m_paare).sum())

        for spalte_a, spalte_b in vote_paare:
            kurz = _kurz(spalte_b)
            werte_a = _spalte(s, spalte_a).to_numpy()[beide]
            werte_b = _spalte(s, spalte_b).to_numpy()[beide]
            if n_paare:
                zeile[f"rate_{kurz}_a"] = (
                    100.0 * float((werte_a > vorlage.schwelle).sum()) / n_paare)
                zeile[f"rate_{kurz}_b"] = (
                    100.0 * float((werte_b > vorlage.schwelle).sum()) / n_paare)
                zeile[f"diff_{kurz}"] = zeile[f"rate_{kurz}_b"] - zeile[f"rate_{kurz}_a"]
                zeile[f"median_delta_{kurz}"] = float(np.median(werte_b - werte_a))
            else:
                zeile[f"rate_{kurz}_a"] = np.nan
                zeile[f"rate_{kurz}_b"] = np.nan
                zeile[f"diff_{kurz}"] = np.nan
                zeile[f"median_delta_{kurz}"] = np.nan

        for spalte_a, spalte_b in hemo_paare:
            kurz = _kurz(spalte_b)
            werte_a = _spalte(s, spalte_a)
            werte_b = _spalte(s, spalte_b)
            zeile[f"anteil_{kurz}_a"] = _prozent(
                werte_a > hemo_schwelle, werte_a.notna())
            zeile[f"anteil_{kurz}_b"] = _prozent(
                werte_b > hemo_schwelle, werte_b.notna())
            zeile[f"diff_{kurz}"] = (
                zeile[f"anteil_{kurz}_b"] - zeile[f"anteil_{kurz}_a"])

        zeilen.append(zeile)

    return pd.DataFrame(zeilen)


# ---------------------------------------------------------------------------
# 2. Plots
# ---------------------------------------------------------------------------
#
# Durchgehend: Farbe kommt aus _gruppenfarben (dasselbe Set hat in jeder Abbildung dieselbe Farbe),
# Linienart aus linienstil (Kandidat durchgezogen, Boden gestrichelt, Decke gepunktet).
#
# Fehlt einer Abbildung ihre Spalte, gibt sie None zurueck statt eine leere Achse zu zeichnen.
# build_report sammelt diese Faelle mit Begruendung ins Manifest, damit die Luecke dokumentiert ist und nicht nur fehlt.

FIGSIZE = (5.5, 4.2)


def _stil(
    ax,
    titel: str,
    x: str,
    y: str,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
) -> None:
    """Gemeinsamer Achsenstil, damit die Abbildungen zu den bisherigen passen.

    Args:
        ax: Achse.
        titel, x, y: Titel und Achsenbeschriftungen.
        xlim, ylim: Achsengrenzen als (unten, oben). Ein None darin laesst
            die Seite automatisch -- (0, 0.05) begrenzt also nur oben, und
            (None, 60) nur die rechte Seite. Gebraucht, weil mehrere
            Abbildungen von einzelnen Ausreissern auseinandergezogen werden:
            P1 reicht bis 190 Residuen, obwohl 95 % unter 50 liegen, und bei
            der ECDF von mic_apex steckt alles Interessante unter y = 0,05.
    """
    ax.set_title(titel)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(alpha=cfg.plot_grid_alpha)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)


# markerscale vergroessert NUR die Legendensymbole, nicht die Daten.
# Noetig ist das bei Streudiagrammen: P5 und P6 zeichnen mit s=4 bzw. s=6,
# und so klein ist in der Legende keine Farbe mehr zu unterscheiden.
# Linien- und Balkenabbildungen brauchen es NICHT -- P9 etwa hat ohnehin
# grosse Marker, und ein gemeinsamer Default fuer beide Sorten macht die
# einen unlesbar oder die anderen plump. Deshalb zwei Werte.
LEGENDE_MARKERSCALE_STREU: float = 2.5
LEGENDE_MARKERSCALE_LINIE: float = 1.0


def _legende(ax, markerscale: float | None = None,
             standard: float = LEGENDE_MARKERSCALE_LINIE, **kw):
    """ax.legend() mit einheitlicher Schriftgroesse.

    Args:
        ax: Achse.
        markerscale: vom Aufrufer gesetzt, schlaegt `standard`.
        standard: Default dieser Abbildungsart.
    """
    kw.setdefault("fontsize", 8)
    return ax.legend(
        markerscale=standard if markerscale is None else markerscale, **kw
    )


def _farben(
    sets: Mapping[str, SequenceSet],
    farben: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Farbzuordnung: entweder vorgegeben oder aus der Position abgeleitet.

    _gruppenfarben vergibt nach der POSITION im uebergebenen Dict. Wer eine
    Teilauswahl plottet -- etwa nur Decke, Torres und Aguirre Big --, bekommt
    deshalb andere Farben als in der Abbildung ueber alle sieben Sets.
    Derselbe Satz haette dann in zwei Abbildungen derselben Arbeit zwei
    Farben.

    Mit `farben` laesst sich eine feste Zuordnung durchreichen, die einmal
    aus der vollen Satzliste gebaut wurde:

        FARBKARTE = dict(zip(alle_sets, cfg.plot_farben))
        plot_p2_ecdf(teilauswahl, "mic_apex", farben=FARBKARTE)

    Raises:
        KeyError: wenn ein Set in `farben` fehlt. Lieber laut als mit einer
            stillschweigend ergaenzten Ersatzfarbe.
    """
    if farben is None:
        return _gruppenfarben(sets)
    fehlend = [n for n in sets if n not in farben]
    if fehlend:
        raise KeyError(
            f"Keine Farbe fuer {fehlend} in der uebergebenen Farbkarte. "
            f"Vorhanden: {sorted(farben)}."
        )
    return {n: farben[n] for n in sets}


def _hat_werte(sets: Mapping[str, SequenceSet], spalte: str) -> bool:
    """True, wenn mindestens ein Set in dieser Spalte etwas anderes als NaN hat."""
    return any(_spalte(s, spalte).notna().any() for s in sets.values())


def plot_p1_laengen(
    sets: Mapping[str, SequenceSet],
    decke: str = DECKE,
    marken: Sequence[float] = (),
    farben: Mapping[str, str] | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    markerscale: float | None = None,
    titel: str | None = None,
) -> plt.Figure:
    """P1: Laengenverteilung aller Sets ueberlagert.

    Sanity-Check und Erklaerung fuer die Coverage-Luecken in T1.

    Relative Haeufigkeit statt absoluter Zahlen, weil die Sets verschieden
    gross sind (50 000 gegen 1 938). Als Stufenkurve, weil Laenge ganzzahlig ist,
    geglaettete Kurven erfinden dort Zwischenwerte.

    Args:
        sets: die Sets des Laufs.
        decke: Name des Deckensets, bestimmt die Linienart.
        marken: senkrechte Linien, z.B. Laengengates der Tools (10, 100).
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    farbkarte = _farben(sets, farben)
    for name, s in sets.items():
        laengen = s.data["length"].to_numpy()
        if not len(laengen):
            continue
        kanten = np.arange(laengen.min(), laengen.max() + 2) - 0.5
        anteile, _ = np.histogram(laengen, bins=kanten, density=False)
        ax.step(kanten[:-1] + 0.5, anteile / len(laengen), where="mid",
                color=farbkarte[name], linestyle=linienstil(name, decke),
                linewidth=1.8, label=f"{name} (n={len(laengen)})")
    for marke in marken:
        ax.axvline(marke, color="0.4", linewidth=0.8, linestyle=(0, (1, 3)))
    _stil(ax, titel or "Laengenverteilung", "Laenge (Residuen)", "Anteil der Sequenzen",
          xlim=xlim, ylim=ylim)
    _legende(ax, markerscale=markerscale)
    fig.tight_layout()
    return fig


def standard_schwelle(
    metrik: str,
    sets: Mapping[str, SequenceSet],
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
    decke: str = DECKE,
) -> float | None:
    """Senkrechte Schwelle fuer P2, je nach Metrik.

    MIC-Spalten bekommen Torres' 64 µmol/L.
    Perplexitaeten bekommen den Median des Deckensets, eine absolute PPL-Schwelle gibt es nicht,
    die Decke IST der Massstab. Alles andere bekommt keine Linie, statt eine erfundene zu zeichnen.
    """
    reg = SPALTEN if registry is None else registry
    roh_ania = reg["ania"]
    mic_spalten = {str(reg["apex_mittel"]), str(reg["apex_geom"])}
    mic_spalten |= {roh_ania} if isinstance(roh_ania, str) else set(roh_ania)
    if metrik in mic_spalten:
        return MIC_SCHWELLE
    if metrik in {str(reg["ppl"]), str(reg["pppl"])} and decke in sets:
        werte = _spalte(sets[decke], metrik).dropna()
        return float(werte.median()) if len(werte) else None
    return None


def plot_p2_ecdf(
    sets: Mapping[str, SequenceSet],
    metrik: str,
    schwelle: float | None = None,
    log: bool | None = None,
    decke: str = DECKE,
    farben: Mapping[str, str] | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    markerscale: float | None = None,
    titel: str | None = None,
) -> plt.Figure | None:
    """P2 -- ECDF einer Metrik, alle Sets, mit Schwelle als Vertikale.

    ECDF statt Violin: Schwellenanteile direkt ablesbar, keine Glaettungsartefakte
    und Verteilungen mit sehr verschiedenen n bleiben vergleichbar.

    Args:
        sets: die Sets des Laufs.
        metrik: Spaltenname.
        schwelle: Position der Vertikalen. None -> keine Linie.
        log: logarithmische x-Achse. None -> automatisch fuer MIC-Spalten,
            die ueber Groessenordnungen streuen.
        decke: bestimmt die Linienart.

    Returns:
        None, wenn kein Set die Spalte mit Werten hat.
    """
    if not _hat_werte(sets, metrik):
        return None
    if log is None:
        log = metrik.startswith("mic_") or "_mic_" in metrik

    fig, ax = plt.subplots(figsize=FIGSIZE)
    farbkarte = _farben(sets, farben)
    for name, s in sets.items():
        werte = _spalte(s, metrik).dropna().to_numpy()
        if log:
            werte = werte[werte > 0]     # log-Achse vertraegt keine Nullen
        if not len(werte):
            continue
        x = np.sort(werte)
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=farbkarte[name],
                linestyle=linienstil(name, decke), linewidth=1.8,
                label=f"{name} (n={len(x)})")
    if schwelle is not None:
        ax.axvline(schwelle, color="0.3", linewidth=1.0, linestyle=(0, (4, 2)))
    if log:
        ax.set_xscale("log")
    _stil(ax, titel or f"ECDF: {metrik}", metrik, "Anteil <= x", xlim=xlim, ylim=ylim)
    _legende(ax, markerscale=markerscale)
    fig.tight_layout()
    return fig


def plot_p3_vote_pattern(
    sets: Mapping[str, SequenceSet],
    regel: VoteRule | None = None,
    decke: str = DECKE,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    markerscale: float | None = None,
    titel: str | None = None,
) -> plt.Figure:
    """P3 -- gestapelter Balken der Stimmenzahl (0/1/2/3) pro Set.

    Zeigt die Konsensstruktur, nicht nur die Kopfzahl.

    Die Anteile gehen ueber ALLE Zeilen und summieren sich auf 100 %,
    die unvollstaendigen Votes als eigenes Segment. Nur so sieht man an der Abbildung,
    dass ein Set schlechte Coverage hat. In T2 steht das in einer eigenen Spalte, hier waere es sonst unsichtbar.

    Sequenzielle Farben statt Gruppenfarben: die Stimmenzahl ist eine
    Ordnung, keine Kategorie.
    """
    regel = regel or VoteRule(spalten=tuple(SPALTEN["vote"]))
    m = len(regel.spalten)
    stufen = list(range(m + 1))

    namen = list(sets)
    anteile = np.zeros((len(namen), m + 2))
    for i, name in enumerate(namen):
        d = regel.apply(sets[name]).data
        n = len(d)
        if not n:
            continue
        for stufe in stufen:
            anteile[i, stufe] = 100.0 * float((d["n_votes"] == stufe).sum()) / n
        anteile[i, m + 1] = 100.0 * float((~d["vote_complete"]).sum()) / n

    cmap = plt.get_cmap(cfg.plot_cmap)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    unten = np.zeros(len(namen))
    for stufe in stufen:
        ax.bar(namen, anteile[:, stufe], bottom=unten,
               color=cmap(stufe / max(m, 1)), label=f"{stufe} Stimmen")
        unten += anteile[:, stufe]
    if anteile[:, m + 1].any():
        ax.bar(namen, anteile[:, m + 1], bottom=unten, color="0.75",
               hatch="//", label="unvollstaendig")
    _stil(ax, titel or "Verteilung der Stimmenzahl", "", "Anteil der Sequenzen (%)",
          xlim=xlim, ylim=ylim)
    ax.tick_params(axis="x", rotation=45)
    for beschriftung in ax.get_xticklabels():
        beschriftung.set_ha("right")
    _legende(ax, markerscale=markerscale, ncol=2)
    fig.tight_layout()
    return fig


def plot_p4_apex_vs_ania(
    sets: Mapping[str, SequenceSet],
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
    farben: Mapping[str, str] | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    titel: str | None = None,
) -> plt.Figure | None:
    """P4: Streudiagramm APEX gegen ANIA pro Set, log-log,
    mit Identitaetslinie und Spearman rho. Macht die APEX-Konservativitaet unmittelbar sichtbar.

    Returns:
        None, wenn keine ANIA-Spalte Werte hat, der CsvScorer dafuer ist noch nicht gebaut.
        build_report vermerkt das im Manifest.
    """
    reg = SPALTEN if registry is None else registry
    apex = str(reg["apex_mittel"])
    roh_ania = reg["ania"]
    ania_spalten = [roh_ania] if isinstance(roh_ania, str) else list(roh_ania)
    ania = next((c for c in ania_spalten if _hat_werte(sets, c)), None)
    if ania is None or not _hat_werte(sets, apex):
        return None

    namen = [n for n in sets if _spalte(sets[n], ania).notna().any()]
    spalten_n = min(3, max(1, len(namen)))
    zeilen_n = int(np.ceil(len(namen) / spalten_n))
    fig, achsen = plt.subplots(zeilen_n, spalten_n,
                               figsize=(3.2 * spalten_n, 3.0 * zeilen_n),
                               squeeze=False)
    farbkarte = _farben(sets, farben)

    for achse, name in zip(achsen.flat, namen):
        paar = pd.concat([_spalte(sets[name], apex), _spalte(sets[name], ania)],
                         axis=1).dropna()
        paar = paar[(paar.iloc[:, 0] > 0) & (paar.iloc[:, 1] > 0)]
        if len(paar):
            achse.scatter(paar.iloc[:, 0], paar.iloc[:, 1], s=4, alpha=0.25,
                          color=farbkarte[name], edgecolors="none")
            grenzen = [min(paar.min()), max(paar.max())]
            achse.plot(grenzen, grenzen, color="0.3", linewidth=0.8,
                       linestyle=(0, (4, 2)))
            achse.set_xscale("log")
            achse.set_yscale("log")
        rho = np.nan
        genug = (len(paar) >= 3 and paar.iloc[:, 0].nunique() > 1
                 and paar.iloc[:, 1].nunique() > 1)
        if genug:
            rho = float(stats.spearmanr(paar.iloc[:, 0], paar.iloc[:, 1])[0])
        achse.set_title(f"{name}  rho={rho:.2f}  n={len(paar)}", fontsize=9)
        achse.set_xlabel(apex, fontsize=8)
        achse.set_ylabel(ania, fontsize=8)
        achse.grid(alpha=cfg.plot_grid_alpha)
        # Gleiche Grenzen auf allen Facetten, sonst vergleicht man Ausschnitte.
        if xlim is not None:
            achse.set_xlim(*xlim)
        if ylim is not None:
            achse.set_ylim(*ylim)
    for achse in achsen.flat[len(namen):]:
        achse.set_visible(False)
    # Facettentitel nennen Satz, rho und n; `titel` setzt zusaetzlich eine
    # Ueberschrift ueber das ganze Raster.
    if titel:
        fig.suptitle(titel)
    fig.tight_layout()
    return fig


def plot_p5_shuffle(
    sets: Mapping[str, SequenceSet],
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
    decke: str = DECKE,
    farben: Mapping[str, str] | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    markerscale: float | None = None,
    titel: str | None = None,
) -> plt.Figure | None:
    """P5: x = PPL original, y = mittlere PPL der Permutationen, ein Punkt pro Sequenz, Identitaetslinie.

    Punkte oberhalb der Linie haben Ordnungsinformation.
    Diese eine Abbildung erklaert den Shuffle-Score vollstaendigdeutlich.

    Die y-Groesse steht in KEINER Spalte: ShuffleScorer liefert R, logR, z, p,
    sd und das Flag, nicht die Permutations-PPL selbst. Sie ist aber exakt rekonstruierbar.
    logR ist definitionsgemaess mean_k L(pi_k) - L(s), und PPL = exp(L), also

        PPL_shuffle = PPL_original * exp(logR)

    Das ist das geometrische Mittel der Permutations-PPL:
    gemittelt wird ueber die Permutationen das Log, nicht die PPL.
    Eine zusaetzliche Spalte im Scorer ist nicht noetig.

    Returns:
        None, wenn PPL oder logR fehlen.
    """
    reg = SPALTEN if registry is None else registry
    ppl_spalte, logr_spalte = str(reg["ppl"]), str(reg["shuffle_logR"])
    if not (_hat_werte(sets, ppl_spalte) and _hat_werte(sets, logr_spalte)):
        return None

    fig, ax = plt.subplots(figsize=FIGSIZE)
    farbkarte = _farben(sets, farben)
    grenzen: list[float] = []
    for name, s in sets.items():
        paar = pd.concat([_spalte(s, ppl_spalte), _spalte(s, logr_spalte)],
                         axis=1).dropna()
        paar = paar[paar.iloc[:, 0] > 0]
        if not len(paar):
            continue
        original = paar.iloc[:, 0].to_numpy()
        permutiert = original * np.exp(paar.iloc[:, 1].to_numpy())
        ax.scatter(original, permutiert, s=4, alpha=0.25, color=farbkarte[name],
                   edgecolors="none", label=f"{name} (n={len(original)})")
        grenzen += [original.min(), original.max(),
                    permutiert.min(), permutiert.max()]
    if grenzen:
        spanne = [min(grenzen), max(grenzen)]
        ax.plot(spanne, spanne, color="0.3", linewidth=0.8, linestyle=(0, (4, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
    _stil(ax, titel or "Shuffle: Ordnung gegen Komposition",
          f"{ppl_spalte} (original)", "PPL der Permutationen (geom. Mittel)",
          xlim=xlim, ylim=ylim)
    legende = _legende(ax, markerscale=markerscale,
                       standard=LEGENDE_MARKERSCALE_STREU)
    for griff in legende.legend_handles:
        griff.set_alpha(1.0)
    fig.tight_layout()
    return fig


def plot_p6_novelty_vs_aktivitaet(
    sets: Mapping[str, SequenceSet],
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
    farben: Mapping[str, str] | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    markerscale: float | None = None,
    titel: str | None = None,
) -> plt.Figure | None:
    """P6: x = ident_train, y = mic_apex.

    Die Memorisierungspruefung: sitzen die potenten Sequenzen alle bei hoher Identitaet, hat das Modell kopiert.

    Returns:
        None, wenn max_ident_train keine Werte hat, der TrainSimilarityScorer
        also nicht mitgelaufen ist. Bewusst KEIN Ersatz durch
        max_ident_bekannt: das waere eine Novelty-Abbildung mit der
        Beschriftung einer Memorisierungspruefung.
    """
    reg = SPALTEN if registry is None else registry
    id_train, apex = str(reg["id_train"]), str(reg["apex_mittel"])
    if not (_hat_werte(sets, id_train) and _hat_werte(sets, apex)):
        return None

    fig, ax = plt.subplots(figsize=FIGSIZE)
    farbkarte = _farben(sets, farben)
    for name, s in sets.items():
        paar = pd.concat([_spalte(s, id_train), _spalte(s, apex)], axis=1).dropna()
        paar = paar[paar.iloc[:, 1] > 0]
        if not len(paar):
            continue
        ax.scatter(paar.iloc[:, 0], paar.iloc[:, 1], s=4, alpha=0.25,
                   color=farbkarte[name], edgecolors="none",
                   label=f"{name} (n={len(paar)})")
    ax.set_yscale("log")
    ax.axhline(MIC_SCHWELLE, color="0.3", linewidth=1.0, linestyle=(0, (4, 2)))
    _stil(ax, titel or "Memorisierung: Identitaet gegen Aktivitaet",
          id_train, f"{apex} (µmol/L)",
          xlim=xlim, ylim=ylim)
    legende = _legende(ax, markerscale=markerscale,
                       standard=LEGENDE_MARKERSCALE_STREU)
    for griff in legende.legend_handles:
        griff.set_alpha(1.0)
    fig.tight_layout()
    return fig


def plot_p7_komposition(
    sets: Mapping[str, SequenceSet],
    decke: str = DECKE,
    titel: str | None = None,
) -> plt.Figure | None:
    """P7: Heatmap Sets x 20 AS als z-Scores gegen die Decke.

    Rechnet die Anteile NICHT selbst, sondern nimmt die Tabelle von
    CompositionComparison aus evaluation.py (Spalten anteil, anteil_referenz, n_residuen) und bildet daraus:

        z = (p_set - p_decke) / sqrt(p_decke * (1 - p_decke) / n_residuen)

    also den binomialen Standardfehler. Der Unterschied zum log2-Enrichment,
    das CompositionComparison zeichnet: z beruecksichtigt n.
    Derselbe Anteilsunterschied ist bei 50 000 Sequenzen ein starker Befund
    und bei 1 938 Rauschen. Das Enrichment sieht in beiden Faellen gleich aus.

    Divergierende Farbskala statt cfg.plot_cmap: z hat ein Vorzeichen
    und eine sequenzielle Skala wie viridis macht "deutlich weniger" und
    "deutlich mehr" optisch gleich auffaellig, ohne die Richtung zu zeigen.

    Returns:
        None, wenn das Deckenset fehlt, ohne Referenz, gibt es keinen z-Score.
    """
    if decke not in sets:
        return None

    ergebnis = CompositionComparison(reference=decke).compare(dict(sets))
    tab = ergebnis.table
    for figur in ergebnis.figures.values():
        plt.close(figur)          # nur die Tabelle wird gebraucht

    standardfehler = np.sqrt(
        tab["anteil_referenz"] * (1.0 - tab["anteil_referenz"]) / tab["n_residuen"]
    )
    tab = tab.assign(z=(tab["anteil"] - tab["anteil_referenz"]) / standardfehler)
    matrix = tab.pivot(index="gruppe", columns="aminosaeure", values="z")
    matrix = matrix.reindex([n for n in sets if n in matrix.index])

    grenze = float(np.nanmax(np.abs(matrix.to_numpy()))) or 1.0
    fig, ax = plt.subplots(figsize=(max(6.0, 0.35 * matrix.shape[1] + 2),
                                    0.45 * matrix.shape[0] + 2))
    bild = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", aspect="auto",
                     vmin=-grenze, vmax=grenze)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns)
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set_title(titel or f"Aminosaeure-Komposition als z-Score gegen {decke}")
    fig.colorbar(bild, ax=ax, label="z (Standardfehler)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Plots, nur mit build_report(optional=True)
# ---------------------------------------------------------------------------

def plot_p8_position(
    sets: Mapping[str, SequenceSet],
    top_k: int = 3,
    max_length: int | None = None,
) -> dict[str, plt.Figure]:
    """P8: Positionsprofil ueber PositionalComparison.

    Gezeichnet werden die haeufigsten Aminosaeuren je Position. Eine Ladungs-
    oder Hydrophobizitaetskurve ueber die relative Position waere die  aussagekraeftigere Variante,
    braeuchte aber eine Aminosaeureskala (Kyte-Doolittle o.ae.), die es im Paket nicht gibt,
    also einen neuen Scorer statt einer Wiederverwendung.

    Gibt ein DICT zurueck, nicht eine Figure:
    PositionalComparison liefert eine Heatmap PRO Set, sieben Sets passen nicht in eine Achse.

    Returns:
        {Setname: Figure}. Leer, wenn keine Sequenzen da sind.
    """
    laenge = max_length or int(max(
        (int(s.data["length"].max()) for s in sets.values() if len(s.data)),
        default=50,
    ))
    ergebnis = PositionalComparison(top_k=top_k, max_length=laenge).compare(dict(sets))
    return dict(ergebnis.figures)


def plot_p9_konsens_abfall(
    sets: Mapping[str, SequenceSet],
    regel: VoteRule | None = None,
    decke: str = DECKE,
    farben: Mapping[str, str] | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    markerscale: float | None = None,
    titel: str | None = None,
) -> plt.Figure:
    """P9: % verbleibend gegen Konsensschwelle (1/3, 2/3, 3/3), eine Linie
    pro Set. Kompakte Variante von T2.

    Nenner ist n_bewertbar, genau wie in T2, sonst stehen in Tabelle
    und Abbildung zwei verschiedene Zahlen fuer dieselbe Aussage.
    """
    regel = regel or VoteRule(spalten=tuple(SPALTEN["vote"]))
    m = len(regel.spalten)
    stufen = np.arange(1, m + 1)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    farbkarte = _farben(sets, farben)
    for name, s in sets.items():
        d = regel.apply(s).data
        n_bewertbar = int(d["vote_complete"].sum())
        if not n_bewertbar:
            continue
        anteile = [100.0 * float((d["n_votes"] >= stufe).sum()) / n_bewertbar
                   for stufe in stufen]
        ax.plot(stufen, anteile, marker="o", color=farbkarte[name],
                linestyle=linienstil(name, decke), linewidth=1.8,
                label=f"{name} (n={n_bewertbar})")
    ax.set_xticks(stufen, [f"{int(stufe)}/{m}" for stufe in stufen])
    ax.set_ylim(0, 100)
    _stil(ax, titel or "Konsens-Abfallkurve", "Konsensschwelle", "Anteil positiv (%)",
          xlim=xlim, ylim=ylim)
    _legende(ax, markerscale=markerscale)
    fig.tight_layout()
    return fig


def plot_violin(
    sets: Mapping[str, SequenceSet],
    metrik: str,
    log: bool | None = None,
    schwelle: float | None = None,
    farben: Mapping[str, str] | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    titel: str | None = None,
) -> plt.Figure | None:
    """Violinplot einer Metrik ueber alle Sets, ein Koerper je Satz.

    Ergaenzung zur ECDF aus P2, kein Ersatz: die ECDF laesst Schwellen-
    anteile exakt ablesen, der Violinplot zeigt die FORM der Verteilung --
    Zweigipfligkeit etwa, die in einer ECDF nur als Knick erscheint.

    Bei MIC-Spalten wird auf log10 der WERTE gerechnet und nicht die Achse
    nachtraeglich logarithmiert. Der Unterschied ist nicht kosmetisch:
    violinplot schaetzt die Dichte mit einer Bandbreite im uebergebenen
    Raum. Eine danach auf log gestellte Achse zeigt eine Dichte, die in
    linearem Raum geschaetzt wurde -- die Koerperform waere dann schlicht
    falsch. Die Achse heisst deshalb ehrlich "log10(...)", wie in der
    Praediktoren-Validierung auch.

    Args:
        sets: die Sets des Laufs, Reihenfolge bestimmt die Reihenfolge der
            Koerper.
        metrik: Spaltenname.
        log: log10 der Werte. None -> automatisch fuer MIC-Spalten.
        schwelle: waagerechte Linie, in derselben Einheit wie die Rohdaten
            (also 64, nicht log10(64)) -- umgerechnet wird hier.
        farben: feste Farbzuordnung, siehe _farben.
        xlim, ylim: Achsengrenzen; ylim in der DARGESTELLTEN Einheit.
        titel: ueberschreibt den Standardtitel.

    Returns:
        None, wenn kein Set Werte in dieser Spalte hat.
    """
    if not _hat_werte(sets, metrik):
        return None
    if log is None:
        log = metrik.startswith("mic_") or "_mic_" in metrik

    farbkarte = _farben(sets, farben)
    namen, daten = [], []
    for name, s in sets.items():
        werte = _spalte(s, metrik).dropna().to_numpy(dtype=float)
        if log:
            werte = werte[werte > 0]
            werte = np.log10(werte)
        if len(werte):
            namen.append(name)
            daten.append(werte)
    if not daten:
        return None

    fig, ax = plt.subplots(figsize=(1.1 * len(namen) + 2.4, 4.2))
    teile = ax.violinplot(daten, showextrema=False, showmedians=False,
                          widths=0.85)
    for koerper, name in zip(teile["bodies"], namen):
        koerper.set_facecolor(farbkarte[name])
        koerper.set_edgecolor("0.25")
        koerper.set_linewidth(0.6)
        koerper.set_alpha(0.85)

    # Median und Interquartilsabstand als schmaler Balken darueber: der
    # Koerper zeigt die Form, diese drei Zahlen die Lage. Ein Violinplot
    # ohne sie laedt dazu ein, die breiteste Stelle fuer den Median zu
    # halten, und bei schiefen Verteilungen ist sie das nicht.
    for i, werte in enumerate(daten, start=1):
        q1, med, q3 = np.percentile(werte, [25, 50, 75])
        ax.vlines(i, q1, q3, color="0.15", linewidth=4, zorder=3)
        ax.plot(i, med, "o", color="white", markersize=4,
                markeredgecolor="0.15", markeredgewidth=0.8, zorder=4)

    if schwelle is not None:
        ax.axhline(np.log10(schwelle) if log else schwelle,
                   color="0.3", linewidth=1.0, linestyle=(0, (4, 2)))

    ax.set_xticks(range(1, len(namen) + 1))
    ax.set_xticklabels([f"{n}\nn={len(d):,}" for n, d in zip(namen, daten)],
                       fontsize=8)
    y_label = f"log10({metrik})" if log else metrik
    _stil(ax, titel or f"Verteilung: {metrik}", "", y_label,
          xlim=xlim, ylim=ylim)
    fig.tight_layout()
    return fig


def plot_p1_heatmap(
    sets: Mapping[str, SequenceSet],
    max_length: int | None = None,
    bin_breite: int = 2,
    cmap: str = "magma_r",
    titel: str | None = None,
) -> plt.Figure | None:
    """P1 als Heatmap: Sets als Zeilen, Laengenklassen als Spalten.

    Die Linienfassung (plot_p1_laengen) legt sieben zackige Kurven
    uebereinander, von denen die unterste kaum zu sehen ist, und wird von
    einzelnen langen Sequenzen auf eine Achse bis 190 Residuen gezogen,
    obwohl 95 % unter 50 liegen. Als Heatmap verdeckt nichts etwas anderes,
    und der Schwanz laesst sich sauber abschneiden statt zu stauchen.

    ZEILENWEISE normiert: jede Zeile summiert sich ueber ihre Laengen-
    klassen auf 100 %. Ohne das verglichen man die SETGROESSEN -- torres
    mit 50 000 wuerde test_amps mit 19 672 schlicht ueberstrahlen.

    Args:
        sets: die Sets des Laufs, Reihenfolge = Zeilenreihenfolge.
        max_length: letzte dargestellte Laenge. None -> 99. Perzentil ueber
            alle Sets, aufgerundet auf die naechste Klasse. Was darueber
            liegt, kommt in eine Sammelspalte, statt weggelassen zu werden:
            ein abgeschnittener Schwanz, den niemand sieht, ist eine
            stillschweigende Behauptung ueber die Daten.
        bin_breite: Breite einer Laengenklasse in Residuen.
        cmap: sequentielle Colormap. Keine divergierende wie bei P7 -- hier
            gibt es keinen Nullpunkt, von dem aus es in zwei Richtungen
            ginge, sondern nur "wenig" bis "viel".
        titel: ueberschreibt den Standardtitel.

    Returns:
        None, wenn kein Set Sequenzen hat.
    """
    laengen = {n: s.data["length"].to_numpy() for n, s in sets.items()
               if len(s.data)}
    if not laengen:
        return None

    if max_length is None:
        alle = np.concatenate(list(laengen.values()))
        max_length = int(np.ceil(np.percentile(alle, 99) / bin_breite) * bin_breite)

    kanten = np.arange(0, max_length + bin_breite, bin_breite)
    zeilen, namen = [], []
    for name, werte in laengen.items():
        anteile, _ = np.histogram(werte, bins=kanten)
        ueberlauf = int((werte > max_length).sum())
        zeile = np.append(anteile, ueberlauf).astype(float)
        zeilen.append(100.0 * zeile / zeile.sum())
        namen.append(name)

    matrix = np.vstack(zeilen)
    beschriftung = [f"{int(a)}" for a in kanten[:-1]] + [f">{max_length}"]

    fig, ax = plt.subplots(figsize=(0.26 * matrix.shape[1] + 3.0,
                                    0.42 * len(namen) + 1.8))
    bild = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_yticks(range(len(namen)), namen)
    schritt = max(1, len(beschriftung) // 20)
    ax.set_xticks(range(0, len(beschriftung), schritt),
                  beschriftung[::schritt], fontsize=8)
    ax.set_xlabel(f"Laenge (Residuen, Klassen zu {bin_breite})")
    ax.set_title(titel or "Laengenverteilung je Set (zeilenweise normiert)")
    leiste = fig.colorbar(bild, ax=ax)
    leiste.set_label("Anteil der Sequenzen (%)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Orchestrierung
# ---------------------------------------------------------------------------

def build_report(
    sets: Mapping[str, SequenceSet],
    metriken: Sequence[str] | None = None,
    regel: VoteRule | None = None,
    manifest: dict | None = None,
    decke: str = DECKE,
    registry: Mapping[str, tuple[str, ...] | str] | None = None,
    train_sequences: Iterable[str] | None = None,
    paare: Sequence[tuple[str, str]] = REFERENZ_PAARE,
    ecdf_metriken: Sequence[str] | None = None,
    optional: bool = True,
    datum: date | None = None,
) -> PanelReport:
    """Baut alle Tabellen und Pflicht-Plots und fuellt einen PanelReport.

    Fehlende Pflicht-Baselines werden hier abgelehnt:
    ohne Decke gibt es keinen Nenner fuer "Anteil der Decke" und ohne Boeden ist jede Rate bedeutungslos.
    Fehlende Kandidatensets sind dagegen in Ordnung, ihre Zeile faellt einfach weg.

    Nicht gezeichnete Abbildungen landen mit Begruendung unter manifest["uebersprungen"].
    Eine fehlende Abbildung ohne Vermerk ist von einer vergessenen nicht zu unterscheiden.

    Args:
        sets: alle Sets des Laufs.
        metriken: Spalten fuer T7. None -> metriken_standard(registry).
        regel: Vote-Regel. None -> VoteRule ueber der Registry.
        manifest: Grunddaten des Laufs (Checkpoint, Sampler, Seeds, Toolversionen, Git-Commit).
            Wird ergaenzt, nicht ersetzt. Den Git-Commit muss das aufrufende Skript liefern,
            eine Bibliothek sollte dafuer kein git aufrufen.
        decke: Set, gegen das normiert wird.
        registry: Spaltenregistry. None -> SPALTEN.
        train_sequences: Trainingssequenzen des Modells fuer T1.
        paare: Vergleichspaare fuer T7.
        ecdf_metriken: Metriken, fuer die P2 gezeichnet wird.
            None -> die vier aussagekraeftigsten. Alle acht waeren 16 Dateien allein fuer P2.
        optional: auch P8 und P9 bauen.
        datum: fuer den Dateinamen-Stamm. None -> heute.

    Returns:
        PanelReport mit T1-T7, P1-P7 (und P8, P9) sowie gefuelltem Manifest.
        T8 kommt dazu, sobald die Spalten der abweichenden Macrel-Variante
        vorliegen (MacrelRohScorer mitgelaufen).

    Raises:
        ValueError: wenn eine Pflicht-Baseline fehlt.
    """
    reg = SPALTEN if registry is None else registry
    regel = regel or VoteRule(spalten=tuple(reg["vote"]))

    fehlend = [name for name in (decke,) + BOEDEN if name not in sets]
    if fehlend:
        raise ValueError(
            f"Pflicht-Baselines fehlen: {fehlend}. Vorhanden: {list(sets)}. "
            f"Ohne Decke gibt es keinen Nenner fuer 'Anteil der Decke'."
            f"Ohne Boeden keine Spezifitaetskontrolle,eine Konsensrate ohne Referenz ist bedeutungslos."
        )

    tabellen = {
        "T1_sets": tabelle_t1_sets(sets, train_sequences=train_sequences,
                                   registry=reg, decke=decke),
        "T2_panel": tabelle_t2_panel(sets, regel=regel, decke=decke),
        "T3_agreement": tabelle_t3_agreement(sets, regel=regel, decke=decke),
        "T4_aktivitaet": tabelle_t4_aktivitaet(sets, registry=reg, decke=decke),
        "T5_plausibilitaet": tabelle_t5_plausibilitaet(sets, registry=reg, decke=decke),
        "T6_novelty_sicherheit": tabelle_t6_novelty_sicherheit(sets, registry=reg,
                                                               decke=decke),
        "T7_tests": tabelle_t7_tests(sets, metriken=metriken, paare=paare,
                                     registry=reg),
    }

    figures: dict[str, plt.Figure] = {}
    uebersprungen: dict[str, str] = {}

    # T8 vergleicht die beiden Macrel-Laeufe und haengt deshalb nicht an der
    # Die uebrigen Tabellen stehen auf der Hauptzahl; T8 ist die einzige,
    # die beide Macrel-Varianten braucht.
    t8 = tabelle_t8_methionin(sets, regel=regel, decke=decke)
    if t8 is None:
        uebersprungen["T8_methionin"] = (
            "keine Spalte der abweichenden Macrel-Variante mit Werten "
            "(MacrelRohScorer nicht gelaufen)"
        )
    else:
        tabellen["T8_methionin"] = t8

    figures["P1_laengen"] = plot_p1_laengen(sets, decke=decke)

    if ecdf_metriken is None:
        ecdf_metriken = [str(reg[k]) for k in
                         ("apex_mittel", "ppl", "shuffle_logR", "id_bekannt")
                         if k in reg]
    for metrik in ecdf_metriken:
        figur = plot_p2_ecdf(sets, metrik, decke=decke,
                             schwelle=standard_schwelle(metrik, sets, reg, decke))
        if figur is None:
            uebersprungen[f"P2_ecdf_{_slug(metrik)}"] = (
                f"Spalte {metrik} hat keine Werte"
            )
        else:
            figures[f"P2_ecdf_{_slug(metrik)}"] = figur

    figures["P3_vote_pattern"] = plot_p3_vote_pattern(sets, regel=regel, decke=decke)

    for schluessel, bauer, grund in (
        ("P4_apex_vs_ania", lambda: plot_p4_apex_vs_ania(sets, registry=reg),
         "keine ANIA-Spalte mit Werten (CsvScorer noch nicht gebaut)"),
        ("P5_shuffle", lambda: plot_p5_shuffle(sets, registry=reg, decke=decke),
         "ProGen2-PPL oder logR_shuffle fehlen"),
        ("P6_novelty_vs_aktivitaet",
         lambda: plot_p6_novelty_vs_aktivitaet(sets, registry=reg),
         "Spalte max_ident_train hat keine Werte"),
        ("P7_komposition", lambda: plot_p7_komposition(sets, decke=decke),
         f"Deckenset {decke!r} fehlt"),
    ):
        figur = bauer()
        if figur is None:
            uebersprungen[schluessel] = grund
        else:
            figures[schluessel] = figur

    if optional:
        for name, figur in plot_p8_position(sets).items():
            figures[f"P8_position_{_slug(name)}"] = figur
        figures["P9_konsens_abfall"] = plot_p9_konsens_abfall(sets, regel=regel,
                                                              decke=decke)

    voll = dict(manifest or {})
    voll.update({
        "datum": (datum or date.today()).isoformat(),
        "vote_regel": (
            f"{regel.min_votes}/{len(regel.spalten)} bei p>{regel.schwelle:g} "
            f"ueber {', '.join(regel.spalten)} (nan={regel.nan_policy})"
        ),
        "decke": decke,
        "sets": {name: len(s.data) for name, s in sets.items()},
        "registry": {k: list(v) if not isinstance(v, str) else v
                     for k, v in reg.items()},
        "uebersprungen": uebersprungen,
    })

    return PanelReport(tabellen=tabellen, figures=figures, manifest=voll,
                       stem=panel_stem(sets, datum=datum))
