"""external.py -- Scorer, die ein fremdes CLI-Tool in einem eigenen Env aufrufen.

LIEFERUMFANG DIESER DATEI (Paul, Stand 2026-12-01)
--------------------------------------------------
    SubprocessScorer    Template-Method, vollstaendig implementiert
    AntiBP3Kopf         ein Gram-Kopf = ein Subprozess (intern)
    AntiBP3Scorer       Vote + Gram-Aufloesung
    HemoPIScorer        Sicherheit

NICHT enthalten, bleibt bei David
---------------------------------
    MacrelScorer, AMPlifyScorer, DummyVoteScorer

ACHTUNG BEIM MERGEN: SubprocessScorer ist die gemeinsame Basisklasse, die
David fuer Macrel und AMPlify ebenfalls braucht. Wenn er sie unabhaengig
implementiert hat, gibt es zwei Fassungen -- es darf nur eine geben. Diese
hier ist gegen zwei echte Tools getestet (AntiBP3 1.3, HemoPI2 1.3) und
enthaelt die Pruefungen, die sich dabei als notwendig erwiesen haben.

Abhaengigkeitsrichtung (unveraendert): panel importiert aus evaluation,
niemals umgekehrt. evaluation.py bleibt eingefroren.

Conda-Hygiene: fue-amp bleibt sauber. Jedes Tool hat sein eigenes Env, weil
die Abhaengigkeiten konfligieren. Aufruf ueber `conda run -n <env>`.

Zwei Eigenschaften BEIDER Tools, die das Design bestimmen:

  1. Sie koennen MIT Exitcode 0 scheitern und dabei keine Ausgabedatei
     schreiben. Ein returncode-Test erkennt das nicht -- geprueft wird das
     Ergebnis. (AntiBP3: sys.exit() bei zu kurzer Sequenz. HemoPI2: ruft
     intern os.system() und ignoriert Rueckgabewerte.)
  2. Eine einzige Sequenz unterhalb der Mindestlaenge vernichtet den
     GANZEN Aufruf. Das Laengengate muss deshalb VOR dem Schreiben der
     FASTA greifen, nicht beim Parsen danach.

Beide Tools legen Hilfsdateien mit FESTEN Namen im Arbeitsverzeichnis ab
(AntiBP3: sam_input.csv, tempfile_out; HemoPI2: out_len, out2, out4,
ctc_output2, Sequence_1). Jeder Aufruf braucht ein eigenes Verzeichnis.

TODO(paul/david): tool_version() steht bei AntiBP3Kopf und HemoPIScorer
fast gleich da. Liesse sich mit einem Klassenattribut pip_paket in
SubprocessScorer zusammenfassen. Bewusst NICHT gemacht, weil es Code
aendert, der schon getestet ist -- Entscheidung steht aus.

TODO(paul/david): die Env-Namen stehen noch als Klassenattribute hier.
Vorschlag fuer config.py:
    tool_envs: dict[str, str] = field(default_factory=lambda: {
        "macrel": "amp-macrel", "amplify": "amp-amplify",
        "antibp3": "amp-antibp3", "hemopi": "amp-hemopi"})
Nicht umgesetzt, weil config.py Pauls Datei ist.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Sequence

import numpy as np
import pandas as pd

from aguirre.config import TMP_DIR
from aguirre.evaluation import Scorer

# Zeichen, an denen fast alle Tools scheitern (ANIA verwirft sie explizit).
NICHT_KANONISCH = set("BJOUXZ")


# ---------------------------------------------------------------------------
# 1. Basisklasse
# ---------------------------------------------------------------------------

class SubprocessScorer(Scorer, ABC):
    """Ruft ein Fremdtool als Subprozess und gibt dessen Ausgabe als Spalten.

    Unterklassen fuellen nur build_command(), parse_output(), tool_version()
    und die Klassenattribute. Gate, Deduplizieren, Chunking, Tempdateien,
    NaN-Zeilen und Fehlerbehandlung macht score() einmal fuer alle.

    Attributes
    ----------
    env : str
        Name der Conda-Umgebung des Tools.
    min_len, max_len : int | None
        Laengengrenzen des Tools. None = keine Grenze.
    erlaubt_nicht_kanonisch : bool
        False -> Sequenzen mit BJOUXZ bekommen NaN.
    chunk_size : int
        Sequenzen pro Tool-Aufruf. Zu gross sprengt den Speicher des Tools,
        zu klein kostet Prozess-Startzeit (bei HemoPI2 mehrere Sekunden,
        weil dort beim Import ein ESM-Modell geladen wird).
    timeout_s : int
        Abbruch eines einzelnen Aufrufs.
    """

    env: ClassVar[str]
    min_len: ClassVar[int | None] = None
    max_len: ClassVar[int | None] = None
    erlaubt_nicht_kanonisch: ClassVar[bool] = False
    chunk_size: ClassVar[int] = 5000
    timeout_s: ClassVar[int] = 3600

    # Toolversionen, einmal pro Prozess gelesen, gemeinsam fuer alle Instanzen.
    _versionen: ClassVar[dict[str, str]] = {}

    @property
    def fingerprint(self) -> str:
        """Cache-Identitaet: Name PLUS Toolversion.

        Ohne die Version liefert der Cache nach einem `pip install -U`
        stillschweigend alte Zahlen -- und das faellt erst beim Schreiben
        der Diskussion auf.
        """
        return f"{self.name}-v{self.tool_version()}"

    def tool_version(self) -> str:
        """Version des Tools. In der Unterklasse implementieren."""
        raise NotImplementedError

    # -- Vertrag nach aussen -------------------------------------------------

    def score(self, sequences: Sequence[str]) -> pd.DataFrame:
        """Nicht ueberschreiben.

        Returns
        -------
        pd.DataFrame
            len(sequences) Zeilen in Eingabereihenfolge, Spalten == columns.
            Nicht bewertbare Sequenzen: NaN-Zeile, NIEMALS fehlende Zeile.
        """
        seqs = [s.strip().upper() for s in sequences]
        maske = self._bewertbar(seqs)

        # Nur bewertbare UND eindeutige Sequenzen gehen ins Tool.
        zu_rechnen = list(dict.fromkeys(s for s, ok in zip(seqs, maske) if ok))
        if not zu_rechnen:
            return self._nur_nan(len(seqs))

        teile = [
            self._ein_aufruf(zu_rechnen[i : i + self.chunk_size])
            for i in range(0, len(zu_rechnen), self.chunk_size)
        ]
        tabelle = pd.concat(teile, ignore_index=True).set_index("sequence")
        if tabelle.index.has_duplicates:
            raise RuntimeError(f"{self.name}: doppelte Sequenzen in der Ausgabe.")

        # reindex stellt die EINGABEreihenfolge her, dupliziert Mehrfach-
        # vorkommen und setzt NaN fuer alles, was nicht gerechnet wurde.
        # Positionelles Zusammensetzen waere hier der klassische stille Fehler.
        return tabelle.reindex(seqs)[list(self.columns)].reset_index(drop=True)

    # -- Haken fuer Unterklassen --------------------------------------------

    @abstractmethod
    def build_command(self, fasta: Path, out: Path) -> list[str]:
        """Kommandozeile als Liste (kein shell=True, kein String-Join).

        Der Aufruf laeuft mit cwd == Arbeitsverzeichnis, es genuegen also
        die Dateinamen. Soll _conda_run() voranstellen.
        """

    @abstractmethod
    def parse_output(self, out: Path) -> pd.DataFrame:
        """Tool-Ausgabe -> DataFrame mit Spalte "sequence" + self.columns.

        Muss ueber "sequence" joinbar sein, nicht ueber die Zeilenposition:
        manche Tools sortieren um oder lassen Zeilen weg.
        """

    # -- Helfer --------------------------------------------------------------

    def _nur_nan(self, n: int) -> pd.DataFrame:
        return pd.DataFrame(np.nan, index=range(n), columns=list(self.columns))

    def _bewertbar(self, sequences: Sequence[str]) -> np.ndarray:
        """Bool-Maske: welche Sequenzen darf das Tool ueberhaupt sehen.

        Das Gate gehoert in den Scorer, nicht in den Aufrufer -- sonst muss
        jede Auswertung die Laengengrenzen aller Tools kennen.
        """
        maske = np.empty(len(sequences), dtype=bool)
        for i, s in enumerate(sequences):
            ok = True
            if self.min_len is not None and len(s) < self.min_len:
                ok = False
            if self.max_len is not None and len(s) > self.max_len:
                ok = False
            if not self.erlaubt_nicht_kanonisch and (set(s) & NICHT_KANONISCH):
                ok = False
            maske[i] = ok
        return maske

    def gate_gruende(self, sequences: Sequence[str]) -> dict[str, int]:
        """Warum Sequenzen ausgeschlossen werden -- Vorlage fuer T1.

        Returns
        -------
        dict[str, int]
            Anzahl je Grund. Jede Sequenz zaehlt nur fuer ihren ersten Grund.
        """
        g = {"zu_kurz": 0, "zu_lang": 0, "nicht_kanonisch": 0}
        for s in (x.strip().upper() for x in sequences):
            if self.min_len is not None and len(s) < self.min_len:
                g["zu_kurz"] += 1
            elif self.max_len is not None and len(s) > self.max_len:
                g["zu_lang"] += 1
            elif not self.erlaubt_nicht_kanonisch and (set(s) & NICHT_KANONISCH):
                g["nicht_kanonisch"] += 1
        return g

    def _conda_run(self, *args: str) -> list[str]:
        """["conda", "run", "-n", self.env, *args]."""
        return ["conda", "run", "-n", self.env, *args]

    def _run(self, cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
        """Fuehrt cmd aus, mit timeout_s und eingefangenen Kanaelen.

        Notes
        -----
        Wirft NICHT bei returncode != 0, weil beide Tools auch mit Exitcode 0
        scheitern. Der Aufrufer prueft stattdessen, ob die Ausgabedatei
        entstanden ist. Nicht-leeres stderr ist ebenfalls kein Fehlersignal:
        HemoPI2 schreibt dort auf macOS eine harmlose torch-Warnung.
        """
        try:
            return subprocess.run(
                cmd, cwd=cwd, capture_output=True, text=True, timeout=self.timeout_s
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"{self.name}: Timeout nach {self.timeout_s}s.") from e

    def _arbeitsverzeichnis(self) -> Path:
        """Eigenes Verzeichnis je Aufruf unter TMP_DIR/<fingerprint>/."""
        basis = TMP_DIR / self.fingerprint
        basis.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(dir=basis, prefix="lauf_"))

    def _ein_aufruf(self, block: list[str]) -> pd.DataFrame:
        """Ein Tool-Aufruf fuer einen Chunk, mit allen vier Pruefungen."""
        arbeit = self._arbeitsverzeichnis()
        erfolg = False
        try:
            fasta, out = arbeit / "in.fasta", arbeit / "out.csv"
            fasta.write_text(
                "".join(f">s{i}\n{s}\n" for i, s in enumerate(block)),
                encoding="utf-8",
            )
            proc = self._run(self.build_command(fasta, out), cwd=arbeit)

            # 1. Datei da? Beide Tools scheitern MIT Exitcode 0 und ohne
            #    Ausgabe; ein returncode-Test allein erkennt das nicht.
            if not out.is_file():
                raise RuntimeError(
                    f"{self.name}: keine Ausgabedatei, returncode={proc.returncode}. "
                    f"Das Tool kann auch mit Exitcode 0 scheitern.\n"
                    f"stdout: {(proc.stdout or '')[-600:]}\n"
                    f"stderr: {(proc.stderr or '')[-600:]}"
                )

            df = self.parse_output(out)

            # 2. Spalten exakt?
            erwartet = ["sequence"] + list(self.columns)
            if list(df.columns) != erwartet:
                raise RuntimeError(
                    f"{self.name}: parse_output lieferte {list(df.columns)}, "
                    f"erwartet {erwartet}."
                )
            # 3. Veraenderte Sequenzen? Beide Tools kuerzen stillschweigend
            #    (AntiBP3 ueber 50, HemoPI2 ueber 40 Resten).
            fremd = set(df["sequence"]) - set(block)
            if fremd:
                raise RuntimeError(
                    f"{self.name}: {len(fremd)} veraenderte Sequenzen zurueck "
                    f"(Trunkierung?), z.B. {sorted(fremd)[:3]}."
                )
            # 4. Vollstaendig? Fehlende Zeilen sind der stille Fehler schlechthin.
            fehlend = set(block) - set(df["sequence"])
            if fehlend:
                raise RuntimeError(
                    f"{self.name}: {len(fehlend)} von {len(block)} Sequenzen "
                    f"fehlen in der Ausgabe, z.B. {sorted(fehlend)[:3]}."
                )
            erfolg = True
            return df
        finally:
            # Bei Erfolg aufraeumen, bei Fehlschlag die FASTA stehen lassen --
            # ohne sie ist der Fehler nicht reproduzierbar.
            if erfolg:
                shutil.rmtree(arbeit, ignore_errors=True)
            else:
                print(f"[{self.name}] Arbeitsverzeichnis bleibt stehen: {arbeit}")


# ---------------------------------------------------------------------------
# 2. Vote-Familie: AntiBP3
# ---------------------------------------------------------------------------

class AntiBP3Kopf(SubprocessScorer):
    """EIN Gram-Kopf von AntiBP3. Nicht direkt benutzen, nur ueber AntiBP3Scorer.

    AntiBP3 bewertet pro Aufruf genau eine Bakterienklasse (-s {1,2,3}), also
    ist jeder Kopf ein eigener Scorer. Drei davon komponiert AntiBP3Scorer.

    Parameters
    ----------
    kopf : str
        "gp", "gn" oder "gv".
    env : str
        Conda-Umgebung des Tools.
    """

    S_WERT: ClassVar[dict[str, int]] = {"gp": 1, "gn": 2, "gv": 3}
    TOOL_SCHWELLE: ClassVar[dict[str, float]] = {"gp": 0.50, "gn": 0.45, "gv": 0.51}
    CSV_SPALTEN: ClassVar[list[str]] = ["Seq ID", "Sequence", "ML Score", "Prediction"]

    min_len = 8    # darunter: sys.exit() im Tool, toetet den ganzen Aufruf
    max_len = 50   # darueber: lenchk kuerzt stillschweigend auf 50

    def __init__(self, kopf: str, env: str = "amp-antibp3") -> None:
        if kopf not in self.S_WERT:
            raise ValueError(f"kopf muss aus {sorted(self.S_WERT)} sein, war {kopf!r}.")
        self.kopf = kopf
        self.env = env
        self.name = f"antibp3_{kopf}"
        self.columns = [f"p_antibp3__{kopf}"]

    def tool_version(self) -> str:
        """Version aus der Umgebung lesen -- antibp3 hat kein --version."""
        if self.env not in self._versionen:
            cmd = self._conda_run(
                "python", "-c",
                "import importlib.metadata as m; print(m.version('antibp3'))",
            )
            proc = self._run(cmd, cwd=Path.cwd())
            v = (proc.stdout or "").strip().splitlines()[-1] if proc.stdout else ""
            if not v:
                raise RuntimeError(
                    f"Toolversion nicht lesbar (env {self.env!r}). Laeuft "
                    f"`conda run -n {self.env} antibp3 -h`? "
                    f"stderr: {(proc.stderr or '')[-300:]}"
                )
            self._versionen[self.env] = v
        return self._versionen[self.env]

    def build_command(self, fasta: Path, out: Path) -> list[str]:
        # -d 2 ist zwingend: Default 1 gibt NUR positive Peptide aus, und
        # fehlende Zeilen brechen den Join.
        return self._conda_run(
            "antibp3",
            "-i", fasta.name,
            "-o", out.name,
            "-s", str(self.S_WERT[self.kopf]),
            "-j", "1",      # Predict
            "-d", "2",      # alle Peptide
            "-wd", ".",
        )

    def parse_output(self, out: Path) -> pd.DataFrame:
        df = pd.read_csv(out)
        if list(df.columns) != self.CSV_SPALTEN:
            raise RuntimeError(
                f"{self.name}: CSV-Spalten {list(df.columns)}, "
                f"erwartet {self.CSV_SPALTEN}."
            )
        df = df.rename(columns={"Sequence": "sequence", "ML Score": self.columns[0]})
        df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
        # "Prediction" wird verworfen: die Ja/Nein-Entscheidung faellt zentral
        # in VoteRule, nicht je Tool mit je eigener Schwelle.
        return df[["sequence", self.columns[0]]].drop_duplicates(subset="sequence")


class AntiBP3Scorer(Scorer):
    """AntiBP3: Vote plus Gram-Aufloesung.

    Abgestimmt wird mit EINEM benannten Kopf (GV). Die drei Koepfe werden
    bewusst nicht zu einer Stimme verrechnet:

    1. Eine Stimme im Panel braucht einen Klassifikator mit publiziertem
       Arbeitspunkt (AntiBP3: 91,8 % Sensitivitaet bei 6,0 % Falschpositiven).
       Jede Kombination dreier Koepfe erzeugt einen vierten,
       uncharakterisierten Klassifikator.
    2. Alle drei Koepfe lesen DENSELBEN Feature-Vektor: feature_gen(df1, 8)
       baut genau ein terminales Binaerprofil, das an modelRF_GP_aabNC.pkl,
       modelRF_GN_aabNC.pkl und modelSVC_GV_aabNC.pkl geht. Ihre Fehler sind
       damit maximal korreliert; eine interne Mehrheit braechte nach der
       Condorcet-Logik nahezu nichts und gaebe AntiBP3 faktisch dreifaches
       Gewicht im Panel.

    GP und GN liefern ausschliesslich das deskriptive Gram-Label.

    Erzeugte Spalten
    ----------------
    p_antibp3                      Stimme (= GV-Kopf)
    p_antibp3__gp/__gn/__gv        die drei Wahrscheinlichkeiten
    gram_antibp3                   pos/neg/var, argmax ueber die Koepfe
    flag_antibp3_overlap           True bei Laenge < 16

    Notes
    -----
    BEFUND 2026-12-01, gehoert in die Diskussion: die Koepfe sind nicht
    vergleichbar kalibriert. Auf 60 bewerteten echten AMPs lagen die Mediane
    bei GP 0,610, GN 0,565, GV 0,870. Das argmax-Label ist dadurch praktisch
    eine Funktion von p_antibp3__gv allein (var in 38 von 60 Faellen) und
    misst weniger "gegen welche Gruppe" als "welcher Kopf ist hoeher
    kalibriert". Weil alle drei Wahrscheinlichkeiten gecacht werden, ist die
    Regel jederzeit ohne Neuberechnung aenderbar -- spaeter als
    GramRule(Aggregator) mit schwellenbezogener Variante.

    flag_antibp3_overlap: ab 16 Resten sind das N- und das C-terminale
    Fenster disjunkt, darunter ueberlappen sie und die mittleren Reste gehen
    DOPPELT in die Eingabe. Betrifft 39,2 % der generierten Sequenzen. Das
    Modell kann das nicht erkennen -- kein Fehler, kein Hinweis, ein normal
    aussehender Score. Beim Berichten pruefen, ob sich p_antibp3 zwischen den
    Gruppen unter und ueber 16 Resten unterscheidet.
    """

    name = "antibp3"
    KOEPFE: ClassVar[tuple[str, ...]] = ("gp", "gn", "gv")
    VOTE_KOPF: ClassVar[str] = "gv"
    GRAM_LABEL: ClassVar[dict[str, str]] = {"gp": "pos", "gn": "neg", "gv": "var"}
    OVERLAP_LEN: ClassVar[int] = 16

    def __init__(self, env: str = "amp-antibp3") -> None:
        self.koepfe = {k: AntiBP3Kopf(k, env=env) for k in self.KOEPFE}
        self.columns = (
            ["p_antibp3"]
            + [f"p_antibp3__{k}" for k in self.KOEPFE]
            + ["gram_antibp3", "flag_antibp3_overlap"]
        )

    @property
    def fingerprint(self) -> str:
        v = self.koepfe[self.VOTE_KOPF].tool_version()
        return f"antibp3-v{v}-vote_{self.VOTE_KOPF}"

    def score(self, sequences: Sequence[str]) -> pd.DataFrame:
        seqs = [s.strip().upper() for s in sequences]

        # Jeder Kopf liefert schon len(seqs) Zeilen in Eingabereihenfolge,
        # also genuegt spaltenweises Zusammenfuegen.                 (n, 3)
        p = pd.concat([self.koepfe[k].score(seqs) for k in self.KOEPFE], axis=1)
        vollstaendig = p.notna().all(axis=1)                      #  (n,) bool

        erg = pd.DataFrame(index=range(len(seqs)))
        erg["p_antibp3"] = p[f"p_antibp3__{self.VOTE_KOPF}"]
        for k in self.KOEPFE:
            erg[f"p_antibp3__{k}"] = p[f"p_antibp3__{k}"]

        # Label nur fuer vollstaendige Zeilen: idxmax auf einer reinen
        # NaN-Zeile ist nicht definiert.
        label = pd.Series(pd.NA, index=erg.index, dtype=object)
        if bool(vollstaendig.any()):
            gewinner = p.loc[vollstaendig].idxmax(axis=1).str.rsplit("__", n=1).str[-1]
            label.loc[vollstaendig] = gewinner.map(self.GRAM_LABEL)
        erg["gram_antibp3"] = label

        # "boolean" (nullable) statt bool: Gate-Zeilen sind weder True noch
        # False, sondern nicht bewertet -- und isna() muss das sehen, weil
        # Evaluator._score_missing darueber entscheidet, ob eine Zeile in den
        # Cache darf. Ein float64-Rahmen nimmt ausserdem unter pandas 3 kein
        # bool mehr an (TypeError statt stillem Umtypen).
        laengen = np.array([len(s) for s in seqs])
        flag = pd.Series(pd.NA, index=erg.index, dtype="boolean")
        flag.loc[vollstaendig] = laengen[vollstaendig.to_numpy()] < self.OVERLAP_LEN
        erg["flag_antibp3_overlap"] = flag

        return erg[self.columns]


# ---------------------------------------------------------------------------
# 3. Sicherheits-Familie: HemoPI2
# ---------------------------------------------------------------------------

class HemoPIScorer(SubprocessScorer):
    """HemoPI2, Random-Forest-Modell -- Familie Sicherheit.

    Polaritaet ist UMGEKEHRT: ein hoher Wert ist ein Ausschlussgrund, kein
    Beleg. Gehoert deshalb in einen eigenen Vote, nie in den AMP-Vote.

    Modellwahl -m 1 (Random Forest auf kompositionellen Deskriptoren):
    -m 3 (ESM2-t6) und -m 4 (ESM+MERCI, der DEFAULT des Tools) sitzen laut
    Model/config.json auf facebook/esm2_t6_8M_UR50D auf -- num_hidden_layers
    6, hidden_size 320. Das ist genau der Checkpoint, in dem Aguirre Small
    diffundiert und ueber dessen lm_head Small dekodiert. Damit waere Small
    von einem Klassifikator bewertet, der auf seinem eigenen Encoder
    aufsitzt, und Big nicht -- dieselbe Asymmetrie, die Abschnitt 4.2 der
    Eval-Spec fuer die ESM-PPPL ausschliesst. -m 1 ist symmetrisch.
    (Der Effekt ist schwaecher als bei der PPPL, weil das ESM-Modell die
    fertige Sequenz liest und nicht Smalls Latents -- geteilt ist die
    Repraesentation, nicht das Ziel. Die Asymmetrie bleibt trotzdem.)

    Laengengrenzen gemessen, nicht geschaetzt (2026-12-01):
      L = 1, 2  -> Abbruch. composition_calculate.py rechnet die Tripeptid-
                   Komposition als count / (len(seq) - 2); bei L = 2 ist das
                   eine Division durch Null. Eine solche Sequenz im Batch
                   erzeugt KEINE Ausgabedatei (FileNotFoundError auf
                   ctc_output2) -- der ganze Aufruf liefert nichts. Immerhin
                   scheitert es hart, es gibt keine stille Verschiebung.
      L >= 3    -> liefert Werte.
      L > 40    -> lenchk kuerzt stillschweigend auf die ersten 40 Reste.

    Referenz: Rathore et al. 2025, Commun Biol.
    https://webs.iiitd.edu.in/raghava/hemopi2/

    Notes
    -----
    Das Tool laedt beim Import ein ESM-Modell (from_pretrained auf
    Modulebene), auch bei -m 1. Kostet Startzeit, aendert kein Ergebnis --
    aber das Env braucht pytorch, obwohl hemopi2 es nicht deklariert.
    """

    name = "hemopi"
    columns = ["p_hemo_hemopi"]
    env = "amp-hemopi"

    min_len = 3    # darunter ZeroDivisionError, der ganze Aufruf liefert nichts
    max_len = 40   # darueber kuerzt lenchk auf die ersten 40 Reste

    MODELL: ClassVar[int] = 1              # 1 = Random Forest
    TOOL_SCHWELLE: ClassVar[float] = 0.46  # Default des Tools fuer RF
    CSV_SPALTEN: ClassVar[list[str]] = ["SeqID", "Sequence", "ML Score", "Prediction"]

    def tool_version(self) -> str:
        if self.env not in self._versionen:
            cmd = self._conda_run(
                "python", "-c",
                "import importlib.metadata as m; print(m.version('hemopi2'))",
            )
            proc = self._run(cmd, cwd=Path.cwd())
            v = (proc.stdout or "").strip().splitlines()[-1] if proc.stdout else ""
            if not v:
                raise RuntimeError(
                    f"Toolversion nicht lesbar (env {self.env!r}). "
                    f"stderr: {(proc.stderr or '')[-300:]}"
                )
            self._versionen[self.env] = v
        # Modellnummer in den Fingerprint: ein Wechsel auf -m 3 bekommt
        # dadurch eine eigene Cache-Datei statt stillschweigend die alten
        # Zahlen zu liefern.
        return f"{self._versionen[self.env]}-m{self.MODELL}"

    def build_command(self, fasta: Path, out: Path) -> list[str]:
        # -wd ist bei HemoPI2 Pflicht (required=True), anders als bei AntiBP3.
        return self._conda_run(
            "hemopi2_classification",
            "-i", fasta.name,
            "-o", out.name,
            "-j", "1",                      # Predict
            "-m", str(self.MODELL),
            "-t", str(self.TOOL_SCHWELLE),
            "-d", "2",                      # alle Peptide
            "-wd", ".",
        )

    def parse_output(self, out: Path) -> pd.DataFrame:
        df = pd.read_csv(out)
        if list(df.columns) != self.CSV_SPALTEN:
            raise RuntimeError(
                f"{self.name}: CSV-Spalten {list(df.columns)}, "
                f"erwartet {self.CSV_SPALTEN}. Steht dort 'ESM Score', hat "
                f"-m {self.MODELL} nicht gegriffen -- dann waere das "
                f"asymmetrische ESM-Modell benutzt worden."
            )
        df = df.rename(columns={"Sequence": "sequence", "ML Score": self.columns[0]})
        df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
        return df[["sequence", self.columns[0]]].drop_duplicates(subset="sequence")
