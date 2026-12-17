"""external: Scorer, die ein fremdes CLI-Tool in einem eigenen
Env rufen.

Macrel, AMPlify, AntiBP3 und HemoPI folgen demselben Muster: FASTA
schreiben, CLI rufen, CSV parsen, Reihenfolge wiederherstellen. Neu ist
nur der Mechanismus, der Vertrag score(sequences) -> DataFrame bleibt.

    SubprocessScorer    Template-Method: macht die Verrohrung einmal
    MacrelScorer        Vote + Haemolyse (zwei Familien, zwei Spalten)
    AMPlifyScorer       Vote, laeuft im Container
    AntiBP3Kopf         ein Gram-Kopf = ein Subprozess (intern)
    AntiBP3Scorer       Vote + Gram-Aufloesung, komponiert drei Koepfe
    HemoPIScorer        Sicherheit
    DummyVoteScorer     deterministischer Platzhalter ohne installierte Tools

Rueckweg: "sequence" oder "id". Der Standard mappt die Toolausgabe ueber
die Sequenz zurueck und bricht ab, sobald eine fremde Sequenz in der
Ausgabe steht. Das ist zugleich die Trunkierungspruefung, und fuer
AntiBP3 und HemoPI2 ist sie unverzichtbar: die kuerzen still ueber 50
bzw. 40 Resten. Tools, die die Sequenz absichtlich veraendert
zurueckgeben, wuerden an dieser Pruefung fast jede Zeile verlieren,
dafuer gibt es join_ueber = "id" (Begruendung bei MacrelScorer). Die
Trunkierungspruefung gilt dann nicht, an ihre Stelle tritt die Pruefung
auf fremde IDs. Die Zeilenposition bleibt in beiden Faellen tabu.

Zwei Fehlerfaelle bestimmen das Design:

  1. Ein Tool kann mit Exitcode 0 scheitern und keine Ausgabe schreiben.
     AntiBP3 und HemoPI2 tun das, AMPlify aus anderem Grund
     (existiert die Zieldatei schon, schreibt es nichts und endet mit
     0). Ein returncode-Test erkennt das nicht, geprueft wird die
     Ausgabe selbst.
  2. Eine einzige zu kurze Sequenz vernichtet den ganzen Aufruf: AntiBP3
     per sys.exit() unter 8 Resten, HemoPI2 per Division durch Null. Das
     Laengengate greift deshalb VOR dem Schreiben der FASTA.

Beide legen zudem Hilfsdateien mit festen Namen im Arbeitsverzeichnis
ab (AntiBP3: sam_input.csv, tempfile_out; HemoPI2: out_len, out2,
out4, ctc_output2, Sequence_1). Daher cwd und ein eigenes Verzeichnis
je Aufruf.

Conda-Hygiene: jedes Tool hat sein eigenes Env, weil die Abhaengigkeiten
konfligieren. Aufruf ueber `conda run -n <env> ...`, nie per import.
AMPlify ist die Ausnahme: dessen Abhaengigkeiten (Python 3.6, TensorFlow
< 1.13) sind auf aktuellen Kanaelen nicht mehr aufloesbar.
"""


# === 0 Importe ===

# Extern:
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Sequence

import numpy as np
import pandas as pd

# Aus Projekt:
from aguirre.config import TMP_DIR
from aguirre.data import write_fasta
from aguirre.evaluation import Scorer

# Zeichen, an denen fast alle Tools scheitern (ANIA verwirft
# sie explizit).
NICHT_KANONISCH = set("BJOUXZ")

# Headerformat, das data.write_fasta() schreibt: ">AMP_{i}", i =
# Position im uebergebenen Block. Wer ueber die ID joint, rechnet damit
# zurueck. Aendert write_fasta() sein Format, schlaegt der Join auf ->
# nicht still, sondern ueber die Pruefung "IDs, die nicht geschickt
# wurden" in _chunk_scoren().
FASTA_ID = "AMP_{i}"


# === 1 Basisklasse ===

class SubprocessScorer(Scorer, ABC):
    """Ruft ein Fremdtool als Subprocess und gibt dessen Ausgabe
    als Spalten.

    Unterklassen fuellen nur build_command() und parse_output() sowie
    die Klassenattribute. Alles andere: Gate, Chunking, Tempdateien,
    NaN-Zeilen, Fehlerbehandlung macht score() einmal fuer alle.

    Attributes:
        env: Name der Conda-Umgebung des Tools (aus Config). binary:
        Programmname, falls er von name abweicht (AMPlify heisst im
            PATH "AMPlify", der Scorer aber "amplify"). None -> name.
        version_flag: Flag, das die Version ausgibt. conda_flags:
        zusaetzliche Flags vor dem Toolnamen. Leer gelassen,
            weil `conda run` ohne sie der dokumentierte Normalfall ist;
            wenn ein Tool viel auf stdout schreibt und haengt, hilft
            hier ("no-capture-output",).
        min_len: kleinste bewertbare Laenge, None = keine Grenze.
            AntiBP3: 8, HemoPI2: 3, Macrel: None.
        max_len: groesste bewertbare Laenge, None = keine Grenze.
            Macrel: None (bewertet 121 Residuen), AMPlify: 200.
        erlaubt_nicht_kanonisch: False -> Sequenzen mit BJOUXZ bekommen
        NaN. chunk_size: Sequenzen pro Tool-Aufruf.
            Zu gross sprengt den Speicher des Tools, zu klein
            kostet Prozess-Startzeit.
        timeout_s: Abbruch eines einzelnen Aufrufs. max_fehlend_anteil:
        wie viele Sequenzen eines Chunks fehlen duerfen,
            ohne dass score() abbricht. Default 0.0, also keine. Siehe
            Begruendung in _chunk_scoren().
        container_image: gesetzt -> das Tool laeuft nicht in
        einem Conda-Env,
            sondern per `srun --container-image=...` in einem
            Pyxis-Container. Gedacht fuer Werkzeuge, deren
            Abhaengigkeiten nicht mehr aufloesbar sind. Zurzeit nutzt es
            kein Scorer: auf dem THM-Cluster scheitert srun innerhalb
            eines sbatch-Skripts (siehe AMPlifyScorer). Bleibt fuer
            Rechner, auf denen srun laeuft.
        container_ziel: Pfad, unter dem das Arbeitsverzeichnis
        im Container
            erscheint. Pfade, die ins Kommando gehen, muessen vorher
            durch _im_container() (siehe dort).
        srun_flags: zusaetzliche srun-Argumente, etwa -p <partition>.
        eingabe_name, ziel_name: Dateinamen im Arbeitsverzeichnis. Jeder
        Aufruf hat sein eigenes Verzeichnis,
            die Namen muessen also nur innerhalb eines Aufrufs
            eindeutig sein.
        ziel_ist_ordner: True -> das Tool schreibt ein Verzeichnis
        (Macrel, AMPlify),
            False -> eine Datei (AntiBP3, HemoPI2). Entscheidet, worauf
            nach dem Aufruf geprueft wird.
        exitcode_pruefen: False -> ein Exitcode != 0 bricht nicht ab.
        Noetig fuer
            Tools, die auch im Erfolgsfall ungleich null enden. Die
            Pruefung auf die vorhandene Ausgabe greift immer, siehe
            _block_im_verzeichnis().
        ziel_anlegen: True -> das Ausgabeverzeichnis wird vor dem
        Aufruf angelegt.
            Je Unterklasse und nicht global, weil AMPlify es braucht und
            Macrel es selbst anlegt.
        join_ueber: worueber parse_output() auf die Eingabe
        zurueckgemappt wird: "sequence" (Default) oder "id".
            "id" ist noetig, sobald ein Tool die Sequenz VERAENDERT
            zurueckgibt (siehe MacrelScorer, Befund 1). Die ID ist
            ebenso robust gegen Umsortieren und weggelassene Zeilen; die
            Zeilenposition bleibt tabu.
    """

    env: ClassVar[str]
    binary: ClassVar[str | None] = None
    version_flag: ClassVar[str] = "--version"
    conda_flags: ClassVar[tuple[str, ...]] = ()
    min_len: ClassVar[int | None] = None
    max_len: ClassVar[int | None] = None
    erlaubt_nicht_kanonisch: ClassVar[bool] = False
    chunk_size: ClassVar[int] = 5000
    timeout_s: ClassVar[int] = 3600
    max_fehlend_anteil: ClassVar[float] = 0.0
    container_image: ClassVar[str | None] = None
    container_ziel: ClassVar[str] = "/arbeit"
    srun_flags: ClassVar[tuple[str, ...]] = ()
    join_ueber: ClassVar[str] = "sequence"
    ziel_anlegen: ClassVar[bool] = False
    eingabe_name: ClassVar[str] = "in.faa"
    ziel_name: ClassVar[str] = "out"
    ziel_ist_ordner: ClassVar[bool] = True
    exitcode_pruefen: ClassVar[bool] = True

    # Prozessweiter Cache der Toolversionen, Schluessel Klasse +
    # Env. Ohne den ruft jeder Zugriff auf fingerprint einen
    # Subprocess und fingerprint steckt in Evaluator._cache_path,
    # wird also oft gelesen.
    _versionen: ClassVar[dict[str, str]] = {}

    @property
    def fingerprint(self) -> str:
        """Cache-Identitaet: Name + Toolversion.

        Ohne die Version liefert der Cache nach einem `pip install -U`
        stillschweigend alte Zahlen.

        Der Rueckgabewert wird als Dateiname benutzt
        (Evaluator._cache_path), und das dort ohne weitere Pruefung:
        evaluation.py ist eingefroren. Deshalb wird hier bereinigt und
        nicht erst in tool_version(): sonst haengt die Garantie daran,
        dass keine Unterklasse tool_version() ueberschreibt und ein
        Schraegstrich in der Version legt den Lauf mit einem
        FileNotFoundError im Cache-Pfad lahm.
        """
        return self._dateiname_tauglich(f"{self.name}-v{self.tool_version()}")

    def tool_version(self) -> str:
        """Liest die Version des Tools, einmal pro Prozess gecacht.

        Bei Fehlschlag "unbekannt", aber mit Warnung, weil der Cache
        damit unsicher wird: zwei verschiedene Toolversionen teilen sich
        dann denselben Cache-Eintrag und die zweite liefert die Zahlen
        der ersten.

        Returns:
            Versionsnummer als dateinamentauglicher String,
            oder "unbekannt".
        """
        schluessel = f"{type(self).__name__}:{getattr(self, 'env', '?')}"
        if schluessel in SubprocessScorer._versionen:
            return SubprocessScorer._versionen[schluessel]

        version = ""
        try:
            # pruefen=False: manche Tools geben version mit Exitcode !=
            # 0 aus. Der Text zaehlt, nicht der Exitcode.
            fertig = self._run(
                self._conda_run(self.binary or self.name, self.version_flag),
                pruefen=False,
            )
            version = self._version_aus(
                f"{fertig.stdout or ''} {fertig.stderr or ''}")
        except Exception as fehler:                 # noqa: BLE001
            print(f"[{self.name}] Version nicht lesbar: {fehler}")

        if not version:
            print(
                f"[{self.name}] WARNUNG: Toolversion unbekannt. Der "
                f"Score-Cache kann damit Zahlen einer anderen Version "
                f"liefern. "
            )
            version = "unbekannt"

        SubprocessScorer._versionen[schluessel] = version
        return version

    def _version_aus_conda(self, paket: str) -> str:
        """Paketversion aus `conda list -n <env> <paket> --json`.

        Verlaesslicher als eine Toolausgabe zu parsen: AMPlify hat gar
        kein version und ohne Version ist der Score-Cache unsicher.
        """
        try:
            fertig = self._run(
                ["conda", "list", "-n", self.env, "--full-name", paket, "--json"],
                pruefen=False,
            )
            eintraege = json.loads(fertig.stdout or "[]")
        except Exception:                            # noqa: BLE001
            return ""
        for eintrag in eintraege:
            if isinstance(eintrag, dict) and eintrag.get("name") == paket:
                return self._dateiname_tauglich(
                    str(eintrag.get("version", "")))
        return ""

    @staticmethod
    def _version_aus(text: str) -> str:
        """Erste versionsartige Zahlenfolge aus einer Toolausgabe."""
        treffer = re.search(r"\d+(?:\.\d+)+(?:[a-zA-Z0-9.+-]*)", text)
        return SubprocessScorer._dateiname_tauglich(
            treffer.group(0)) if treffer else ""

    @staticmethod
    def _dateiname_tauglich(text: str) -> str:
        """Alles ausser Buchstaben, Ziffern, Punkt, Minus und
        Unterstrich raus.
        """
        return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")

    # --- Vertrag nach aussen ---
    def score(self, sequences: Sequence[str]) -> pd.DataFrame:
        """Fuehrt das Tool aus und mappt die Ausgabe zurueck.
        Nicht ueberschreiben.

        Ablauf in sechs Schritten:

        1. Ergebnis-DataFrame mit NaN in voller Eingabelaenge anlegen.
        2. Gate: _bewertbar() maskiert zu kurze, zu lange,
        nicht-kanonische. 3. Deduplizieren (dict.fromkeys erhaelt die
        Reihenfolge). Bei 50 000
           generierten Sequenzen sparen die Duplikate Rechenzeit.
        4. In chunk_size-Bloecken: FASTA schreiben,
        build_command(), _run(),
           parse_output().
        5. Ergebnisse per Sequenz-Dict auf die Eingabereihenfolge
        zurueckmappen. 6. Pruefen, dass Zeilenzahl und Spalten
        exakt stimmen.

        Sequenzen werden vor allem anderen normalisiert (strip + upper)
        und der Rueckweg laeuft ueber diese normalisierte Form, weil
        Tools die Schreibweise anfassen duerfen. Ein Join ueber die
        Rohform verliert sonst genau die Zeilen, die das Tool
        umgeschrieben hat.

        Returns:
            DataFrame, len(sequences) Zeilen, Spalten ==
            self.columns. Nicht bewertbare Sequenzen: NaN-Zeile,
            NIEMALS fehlende Zeile.
        """
        spalten = list(self.columns)
        anzahl = len(sequences)
        if anzahl == 0:
            return pd.DataFrame({spalte: []
                                for spalte in spalten}, columns=spalten)

        # --- 1 + 2 ---
        normiert = [(seq or "").strip().upper() for seq in sequences]
        bewertbar = self._bewertbar(normiert)
        werte: dict[str, list] = {
            spalte: [np.nan] * anzahl for spalte in spalten}

        # --- 3 ---
        eindeutig = list(dict.fromkeys(
            seq for seq, ok in zip(normiert, bewertbar) if ok
        ))

        if eindeutig:
            # --- 4 ---
            tabelle = self._alle_chunks(eindeutig)

            # --- 5 ---
            nach_sequenz = {
                str(zeile["sequence"]).strip().upper(): zeile
                for _, zeile in tabelle.iterrows()
            }
            for i, (seq, ok) in enumerate(zip(normiert, bewertbar)):
                if not ok:
                    continue
                zeile = nach_sequenz.get(seq)
                if zeile is None:
                    continue
                for spalte in spalten:
                    werte[spalte][i] = zeile[spalte]

        # --- 6 ---
        ergebnis = pd.DataFrame(werte, columns=spalten)
        if len(ergebnis) != anzahl:
            raise RuntimeError(
                f"{self.name}: {len(ergebnis)} Zeilen statt {anzahl}. "
                f"Das verschiebt die Zuordnung zum SequenceSet."
            )
        # Wahrscheinlichkeiten sollen float sein, kategoriale Spalten
        # wie gram_antibp3 bleiben object. Deshalb spaltenweise
        # versuchen statt den ganzen Rahmen auf float zu zwingen.
        for spalte in spalten:
            if ergebnis[spalte].dtype == object:
                try:
                    ergebnis[spalte] = pd.to_numeric(ergebnis[spalte])
                except (ValueError, TypeError):
                    pass
        return ergebnis

    # --- Haken fuer Unterklassen ---
    @abstractmethod
    def build_command(self, fasta: Path, out: Path) -> list[str]:
        """Kommandozeile als Liste (kein shell=True, kein String-Join).

        Soll `conda run -n {self.env} ...` voranstellen, dafuer
        _conda_run() benutzen, damit alle Tools gleich
        aufgerufen werden.

        Args:
            fasta: geschriebene Eingabedatei. out: Pfad, den das Tool
            beschreiben soll. Tools, die ein Verzeichnis erwarten,
                bekommen hier ein Verzeichnis. parse_output() sucht die
                eigentliche Datei dann darin.
        """

    @abstractmethod
    def parse_output(self, out: Path) -> pd.DataFrame:
        """Tool-Ausgabe -> DataFrame mit Schluesselspalte
        + self.columns.

        Die Schluesselspalte heisst "sequence", oder "id", wenn die
        Klasse join_ueber = "id" setzt. Nie die Zeilenposition: manche
        Tools sortieren um, lassen Zeilen weg oder schreiben die Sequenz
        veraendert zurueck (siehe join_ueber).
        """

    # --- Helfer ---
    def _bewertbar(self, sequences: Sequence[str]) -> np.ndarray:
        """Bool-Maske: welche Sequenzen darf das Tool ueberhaupt sehen.

        Das Gate gehoert in den Scorer, nicht in den Aufrufer, sonst
        muss jede Auswertung die Laengengrenzen aller Tools kennen.

        Erwartet bereits normalisierte Sequenzen (strip + upper).
        """
        maske = np.ones(len(sequences), dtype=bool)
        for i, seq in enumerate(sequences):
            if not seq:
                maske[i] = False
            elif self.min_len is not None and len(seq) < self.min_len:
                maske[i] = False
            elif self.max_len is not None and len(seq) > self.max_len:
                maske[i] = False
            elif not self.erlaubt_nicht_kanonisch and (set(seq) & NICHT_KANONISCH):
                maske[i] = False
        return maske

    def gate_gruende(self, sequences: Sequence[str]) -> dict[str, int]:
        """Warum Sequenzen ausgeschlossen werden.

        T1 braucht nicht nur die Coverage, sondern auch ihren Grund: die
        ausgeschlossenen Sequenzen sind nicht zufaellig, sondern die
        kuerzesten und die laengsten. Eine Coverage von 76 % ohne diese
        Aufschluesselung laedt zu der falschen Annahme ein, das fehlende
        Viertel sei eine Zufallsstichprobe.

        Jede Sequenz zaehlt nur fuer ihren ersten Grund, damit die Summe
        der Gruende die Zahl der ausgeschlossenen Sequenzen ergibt.

        Returns:
            dict mit "zu_kurz", "zu_lang", "nicht_kanonisch" und "leer".
        """
        gruende = {"zu_kurz": 0, "zu_lang": 0, "nicht_kanonisch": 0, "leer": 0}
        for seq in ((s or "").strip().upper() for s in sequences):
            if not seq:
                gruende["leer"] += 1
            elif self.min_len is not None and len(seq) < self.min_len:
                gruende["zu_kurz"] += 1
            elif self.max_len is not None and len(seq) > self.max_len:
                gruende["zu_lang"] += 1
            elif not self.erlaubt_nicht_kanonisch and (set(seq) & NICHT_KANONISCH):
                gruende["nicht_kanonisch"] += 1
        return gruende

    def _conda_run(self, *args: str) -> list[str]:
        """["conda", "run", "-n", self.env, *conda_flags, *args]."""
        if not getattr(self, "env", None):
            raise RuntimeError(
                f"{self.name}: kein Conda-Env gesetzt. Klassenattribut `env` "
                f"fuellen oder aus Config beziehen."
            )
        return ["conda", "run", "-n", self.env, *self.conda_flags, *args]

    def _srun_container(self, *args: str, arbeit: Path) -> list[str]:
        """srun-Aufruf mit Pyxis-Container statt `conda run`.

        Arbeit wird auf container_ziel gemountet, alles andere vom Host
        ist im Container unsichtbar, auch $HOME. Pfade in args muessen
        deshalb vorher durch _im_container().

        Dass genau ein Verzeichnis gemountet wird, ist Absicht: FASTA
        und Ausgabe liegen beide direkt unter dem Arbeitsverzeichnis aus
        _tmpdir(), ein zweiter Mount waere also nur eine weitere Stelle,
        an der Pfade auseinanderlaufen koennen.
        """
        if not self.container_image:
            raise RuntimeError(
                f"{self.name}: _srun_container() ohne container_image. "
                f"Klassenattribut setzen oder _conda_run() nehmen."
            )
        return [
            "srun",
            f"--container-image={self.container_image}",
            f"--container-mounts={Path(arbeit)}:{self.container_ziel}",
            *self.srun_flags,
            *args,
        ]

    def _im_container(self, pfad: Path, arbeit: Path) -> str:
        """Host-Pfad unterhalb von arbeit -> sein Pfad im Container.

        Liegt pfad nicht unter arbeit, wirft relative_to() laut und
        sofort. Ein Pfad, den der Container nicht sehen kann, wuerde
        dort als "Datei nicht gefunden" auftauchen und bei einem
        Ausgabeverzeichnis sogar stillschweigend ins Leere schreiben.
        """
        rel = Path(pfad).resolve().relative_to(Path(arbeit).resolve())
        return f"{self.container_ziel}/{rel.as_posix()}"

    def _run(
        self,
        cmd: list[str],
        pruefen: bool | None = None,
        cwd: Path | None = None,
    ) -> subprocess.CompletedProcess:
        """Fuehrt cmd aus, mit timeout_s und eingefangenem stderr.

        Bei returncode != 0 eine Exception mit den letzten stderr-Zeilen
        werfen. Ein stilles Weiterlaufen mit halber Ausgabe ist der
        gefaehrlichste Fehlerfall: die Zahlen sehen dann plausibel aus.

        Args:
            cmd: Kommando als Liste.
            pruefen: False -> Exitcode wird nicht geprueft.
                Nur fuer Versionsabfragen, die manche Tools mit != 0
                beenden. None -> das Klassenattribut
                exitcode_pruefen entscheidet.
            cwd: Arbeitsverzeichnis des Prozesses. AntiBP3 und HemoPI2
            brauchen es:
                sie bekommen `-wd .` und legen Hilfsdateien mit
                FESTEN Namen ab (sam_input.csv, tempfile_out,
                out_len, out2, out4, ctc_output2, Sequence_1). Ohne
                eigenes cwd je Aufruf wuerden parallele Aufrufe
                einander die Dateien ueberschreiben.
        """
        if pruefen is None:
            pruefen = self.exitcode_pruefen
        try:
            fertig = subprocess.run(
                cmd,
                cwd=str(cwd) if cwd is not None else None,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
        except FileNotFoundError as fehler:
            raise RuntimeError(
                f"{self.name}: {cmd[0]!r} nicht gefunden. Ist conda im PATH "
                f"und die Umgebung {getattr(self, 'env', '?')!r} angelegt?"
            ) from fehler
        except subprocess.TimeoutExpired as fehler:
            raise RuntimeError(
                f"{self.name}: Abbruch nach {self.timeout_s} s. Entweder "
                f"chunk_size senken oder timeout_s erhoehen.\n"
                f"Kommando: {' '.join(cmd)}"
            ) from fehler

        if pruefen and fertig.returncode != 0:
            letzte = "\n".join(
                (fertig.stderr or "").strip().splitlines()[-15:])
            raise RuntimeError(
                f"{self.name}: Exitcode {fertig.returncode}.\n"
                f"Kommando: {' '.join(cmd)}\n"
                f"stderr (letzte Zeilen):\n{letzte or '(leer)'}"
            )
        return fertig

    def _tmpdir(self) -> Path:
        """Eigenes Unterverzeichnis unter TMP_DIR, nach
        fingerprint benannt.

        parents=True aus demselben Grund wie in evaluation._tmp_bereit:
        wrath_of_god/tmp ist Scratch und vom rsync ausgeschlossen.
        """
        pfad = Path(TMP_DIR) / self._dateiname_tauglich(self.fingerprint)
        pfad.mkdir(parents=True, exist_ok=True)
        return pfad

    # --- Innereien ---
    def _fasta_sequenzen(self, teil: list[str]) -> list[str]:
        """Was in die FASTA geschrieben wird. Default: die
        Sequenzen selbst.

        Der Einstiegspunkt existiert fuer Werkzeuge, die ihre
        Eingabe veraendern und bei denen man das umgehen will, ohne
        das Werkzeug selbst anzufassen. Gepatcht waere es ein
        vierter, uncharakterisierter Klassifikator und der
        fingerprint wuerde eine Version behaupten, die nicht laeuft.
        Anwendung siehe MacrelRohScorer.

        Wer ihn benutzt, muss join_ueber = "id" setzen: der Rueckweg
        laeuft dann ueber die FASTA-ID auf die Originalsequenz, und die
        Score-Tabelle zeigt das Original, nicht die geschickte Form.
        Ueber die Sequenz gejoint fiele jede Zeile heraus.
        """
        return list(teil)

    def _arbeitsverzeichnis(self) -> Path:
        """Ein frisches Verzeichnis je Aufruf, unter _tmpdir().

        Loest zwei Probleme. Erstens legen AntiBP3 und HemoPI2
        Hilfsdateien mit festen Namen ab; zwei Aufrufe im selben
        Verzeichnis ueberschreiben einander.

        Zweitens macht es die Wiederverwendung alter Ausgaben
        unmoeglich. Vorher hing der Pfad am fingerprint und am
        Blockindex, war also ueber Laeufe hinweg derselbe. Brach ein
        Lauf nach dem Toolaufruf ab, lag die alte Ausgabe noch da, und
        der naechste Lauf las sie, falls das Tool diesmal nichts
        schrieb, mit Zahlen, die zu anderen Sequenzen gehoerten und
        vollkommen plausibel aussahen. Ein mkdtemp kann das nicht.
        """
        return Path(tempfile.mkdtemp(dir=self._tmpdir(), prefix="lauf_"))

    def _alle_chunks(self, eindeutig: list[str]) -> pd.DataFrame:
        """Scort alle eindeutigen Sequenzen in Bloecken und haengt
        sie aneinander.
        """
        bloecke: list[pd.DataFrame] = []
        for start in range(0, len(eindeutig), self.chunk_size):
            teil = eindeutig[start:start + self.chunk_size]
            bloecke.append(
    self._chunk_scoren(
        teil,
        nummer=start //
         self.chunk_size))
        return pd.concat(bloecke, ignore_index=True) if bloecke else pd.DataFrame(
            columns=["sequence", *self.columns]
        )

    def _chunk_scoren(self, teil: list[str], nummer: int) -> pd.DataFrame:
        """Ein Block: FASTA schreiben, Tool rufen, Ausgabe
        parsen, pruefen.

        Die Pruefung am Ende ist der Kern: ein Tool, das die Haelfte
        der Sequenzen stillschweigend weglaesst, erzeugt eine
        Tabelle, die voellig plausibel aussieht und deren Raten alle
        falsch sind. Deshalb bricht score() ab, sobald ueberhaupt
        etwas fehlt (max_fehlend_anteil = 0.0). Stellt sich heraus,
        dass ein Tool regelmaessig einzelne Sequenzen verwirft und
        das in Ordnung ist, wird der Anteil in der Unterklasse
        angehoben und dort begruendet.
        """
        arbeit = self._arbeitsverzeichnis()
        try:
            tabelle = self._block_im_verzeichnis(teil, nummer, arbeit)
        except Exception:
            # Bei Fehlschlag stehen lassen: ohne die FASTA und die
            # Toolausgabe ist der Fehler nicht reproduzierbar. Der Pfad
            # wird gedruckt, weil er auf dem Cluster sonst nicht
            # auffindbar ist.
            print(f"[{self.name}] Arbeitsverzeichnis bleibt stehen: {arbeit}")
            raise
        shutil.rmtree(arbeit, ignore_errors=True)
        return tabelle

    def _block_im_verzeichnis(
        self, teil: list[str], nummer: int, arbeit: Path
    ) -> pd.DataFrame:
        """Der eigentliche Block, in einem fertig
        angelegten Verzeichnis.
        """
        fasta = arbeit / self.eingabe_name
        ziel = arbeit / self.ziel_name
        if self.ziel_anlegen and self.ziel_ist_ordner:
            ziel.mkdir(parents=True, exist_ok=True)

        write_fasta(self._fasta_sequenzen(teil), fasta)
        fertig = self._run(self.build_command(fasta, ziel), cwd=arbeit)

        # Hat das Tool ueberhaupt geschrieben? AntiBP3 und HemoPI2
        # koennen MIT Exitcode 0 scheitern und dabei nichts
        # hinterlassen. AMPlify schreibt stumm nichts, wenn die
        # Zieldatei schon existiert. Ein Exitcode-Test erkennt
        # keines davon.
        da = ziel.is_dir() if self.ziel_ist_ordner else ziel.is_file()
        if not da:
            art = "Verzeichnis" if self.ziel_ist_ordner else "Datei"
            raise RuntimeError(
                f"{self.name}: kein Ausgabe-{art} unter {ziel.name}, "
                f"returncode={fertig.returncode}. Das Tool kann auch mit "
                f"Exitcode 0 scheitern.\n"
                f"stdout: {(fertig.stdout or '')[-600:]}\n"
                f"stderr: {(fertig.stderr or '')[-600:]}"
            )

        tabelle = self.parse_output(ziel)

        schluessel = "id" if self.join_ueber == "id" else "sequence"
        fehlende_spalten = [
            spalte for spalte in [schluessel, *self.columns]
            if spalte not in tabelle.columns
        ]
        if fehlende_spalten:
            raise RuntimeError(
                f"{self.name}: parse_output() lieferte "
                f"{list(tabelle.columns)}, "
                f"es fehlen {fehlende_spalten}. Erwartet sind {schluessel!r} "
                f"plus "
                f"{list(self.columns)}."
            )

        tabelle = tabelle.copy()
        if schluessel == "id":
            # write_fasta() hat die Sequenzen in dieser
            # Reihenfolge als ">AMP_{i}" geschrieben, also laesst
            # sich die ID zurueckrechnen.
            zuordnung = {
    FASTA_ID.format(
        i=i): seq for i,
         seq in enumerate(teil)}
            tabelle["id"] = tabelle["id"].astype(str).str.strip()
            fremde = sorted(set(tabelle["id"]) - set(zuordnung))
            if fremde:
                raise RuntimeError(
                    f"{self.name}: Toolausgabe nennt IDs, die nicht geschickt "
                    f"wurden: "
                    f"{fremde[:5]}. Entweder wurde eine alte Ausgabedatei "
                    f"gelesen, oder das Tool vergibt eigene IDs, "
                    f"dann muss join_ueber auf 'sequence' zurueck."
                )
            tabelle = tabelle.assign(sequence=tabelle["id"].map(zuordnung))
            tabelle = tabelle.drop(columns=["id"])
        else:
            tabelle["sequence"] = (
                tabelle["sequence"].astype(str).str.strip().str.upper()
            )
        tabelle = tabelle.drop_duplicates(subset="sequence", keep="first")

        gesehen = set(tabelle["sequence"])
        fehlend = [seq for seq in teil if seq not in gesehen]
        if fehlend and len(fehlend) / len(teil) > self.max_fehlend_anteil:
            beispiele = ", ".join(fehlend[:3])
            raise RuntimeError(
                f"{self.name}: {len(fehlend)} von {len(teil)} Sequenzen "
                f"fehlen in der Toolausgabe "
                f"(Block {nummer}). Beispiele: {beispiele}. "
                f"Eine halbe Ausgabe ergibt eine Tabelle, die plausibel "
                f"aussieht und deren Raten falsch sind. "
                f"Wenn das Tool diese Sequenzen zu Recht verwirft, "
                f"max_fehlend_anteil in {type(self).__name__} anheben und "
                f"begruenden."
            )

        unbekannt = gesehen - set(teil)
        if unbekannt:
            raise RuntimeError(
                f"{self.name}: Toolausgabe enthaelt {len(unbekannt)} "
                f"Sequenzen, die nicht geschickt wurden, z.B. "
                f"{sorted(unbekannt)[:3]}. "
                f"Wahrscheinlichste Ursache ist stille TRUNKIERUNG: AntiBP3 "
                f"kuerzt ueber 50 Reste, HemoPI2 ueber 40. "
                f"Dann gehoert die Obergrenze als max_len in "
                f"{type(self).__name__}. Veraendert das Tool die Sequenz "
                f"absichtlich wie Macrel, muss join_ueber auf 'id'."
            )
        return tabelle[["sequence", *self.columns]]


# === 2 Vote-Familie: "Ist es ein AMP?" ===

class MacrelScorer(SubprocessScorer):
    """Macrel: Random Forest, liefert Vote und Haemolyse-Propensitaet.

    Zwei Groessen aus zwei Familien, getrennt aggregiert: p_macrel ist
    der AMP-Klassifikator, p_hemo_macrel die
    Haemolyse-Wahrscheinlichkeit (Hemolytic_probability, nicht die
    Hemo/NonHemo-Klasse, die binaere Spalte wuerde Median und kappa in
    tabelle_t6_novelty_sicherheit jeder Aufloesung berauben).
    p_hemo_macrel darf nie in den AMP-Vote.

    CLI: `macrel peptides --fasta <in> --output <dir> --keep-negatives`.
    Referenz: https://github.com/BigDataBiology/macrel

    --keep-negatives ist Pflicht: ohne das Flag gibt Macrel nur die Sequenzen
    aus, die es fuer AMPs haelt, und laesst is_AMP weg. Es existiert in 1.4.0
    und in 1.6.1. --file-output taugt nicht ("only possible for `get-smorfs`
    and `query-ampsphere`"), deshalb Ausgabeverzeichnis plus Dateisuche.

    Die Ausgabe ist tabulatorgetrennt mit sieben Spalten (die Doku nennt
    sechs) und beginnt mit einer Kommentarzeile, die weg muss.
    """
    name = "macrel"
    columns = ["p_macrel", "p_hemo_macrel"]
    env = "amp-macrel"
    binary = "macrel"
    join_ueber = "id"   # Macrel entfernt ein fuehrendes M (siehe
                        # MacrelRohScorer), ein Join ueber die Sequenz
                        # verloere fast jede generierte Zeile
    max_len = None      # ueber 100 Resten warnt Macrel nur, bewertet aber
    min_len = 2         # bei "M" bleibt nach dem Abschneiden der leere
                        # String: macrel_features.py liest
                        # seq[-1] -> IndexError, und das toetet
                        # den ganzen Tool-Aufruf

    # Spaltenkoepfe der Toolausgabe -> Spalten des Panels. An einer
    # Stelle, damit eine Umbenennung in einer neuen Macrel-Version eine
    # Zeile kostet.
    SPALTEN_MAP: ClassVar[dict[str, str]] = {
        "Access": "id",
        "AMP_probability": "p_macrel",
        "Hemolytic_probability": "p_hemo_macrel",
    }

    # Muster, unter denen die Ergebnisdatei im Ausgabeverzeichnis
    # gesucht wird. Macrel haengt seinen --tag davor (Default
    # "macrel.out") und zippt je nach Version. Reihenfolge =
    # Suchreihenfolge. Im CLI-Lauf von 1.6.1 heisst sie
    # "macrel.out.prediction.gz" ("macrel.out" ist Macrels Default-Tag,
    # per --tag aenderbar). Macrel legt zusaetzlich eine README.md in
    # denselben Ordner, die Muster treffen sie nicht.
    DATEI_MUSTER: ClassVar[tuple[str, ...]] = (
        "*prediction*.gz", "*prediction*", "*.out.tsv", "*.tsv", "*.tsv.gz",
    )

    def build_command(self, fasta: Path, out: Path) -> list[str]:
        """`macrel peptides --fasta <in> --output <dir>`.

        --output ist ein VERZEICHNIS, nicht eine Datei. Macrel legt es an.
        """
        return self._conda_run(
            self.binary or self.name, "peptides",
            "--fasta", str(fasta),
            "--output", str(out),
            "--keep-negatives",
        )

    def parse_output(self, out: Path) -> pd.DataFrame:
        """Ergebnisdatei im Ausgabeverzeichnis finden und auf id +
        Spalten bringen.

        Die Datei wird gesucht statt fest benannt: Die Dokumentation
        nennt keinen Namen, und der Praefix haengt an Macrels --tag.
        Wird nichts gefunden, bricht es ab und listet auf, was
        tatsaechlich im Ordner liegt, das ist beim ersten Cluster-Lauf
        die Information, die man braucht.
        """
        datei = self._ergebnisdatei(Path(out))
        # comment="#": Zeile 1 ist "# Prediction from macrel v1.6.1".
        roh = pd.read_csv(datei, sep="\t", comment="#")

        fehlen = [s for s in self.SPALTEN_MAP if s not in roh.columns]
        if fehlen:
            raise RuntimeError(
                f"{self.name}: In {datei.name} fehlen die Spalten {fehlen}. "
                f"Vorhanden: {list(roh.columns)}. Wenn Macrel die Koepfe "
                f"umbenannt hat, SPALTEN_MAP in {type(self).__name__} "
                f"anpassen."
            )
        return roh[list(self.SPALTEN_MAP)].rename(columns=self.SPALTEN_MAP)

    def _ergebnisdatei(self, ordner: Path) -> Path:
        """Erste Datei im Ordner, die auf eines der DATEI_MUSTER passt."""
        if not ordner.is_dir():
            raise RuntimeError(
                f"{self.name}: {ordner} ist kein Verzeichnis. Hat Macrel "
                f"ueberhaupt geschrieben?"
            )
        for muster in self.DATEI_MUSTER:
            treffer = sorted(ordner.glob(muster))
            if treffer:
                return treffer[0]
        vorhanden = sorted(p.name for p in ordner.iterdir())
        raise RuntimeError(
            f"{self.name}: keine Ergebnisdatei in {ordner} gefunden. Gesucht "
            f"wurde nach {list(self.DATEI_MUSTER)}, vorhanden ist "
            f"{vorhanden}. Passendes Muster in DATEI_MUSTER ergaenzen."
        )


class MacrelRohScorer(MacrelScorer):
    """Macrel auf der unveraenderten Sequenz, samt Initiator-Methionin.

    Liefert die abweichende Vergleichsspalte, nicht die Hauptzahl. Die
    Hauptzahl ist MacrelScorer: Macrel, wie es trainiert und
    publiziert ist, inklusive seines eigenen Methionin-Abschneidens.
    Diese Klasse umgeht das, damit sich beziffern laesst, was das
    Abschneiden ausmacht. Macrel bewertet sonst eine andere Sequenz
    als AMPlify und AntiBP3.

    Die Zahl ist mit Vorbehalt zu lesen: Macrels Merkmale sind auf
    gekuerzten Sequenzen trainiert, ein fuehrendes M liegt also
    ausserhalb der Trainingsverteilung. Gemessen ist der Effekt klein
    und nicht signifikant (Median +0,028, Vorzeichentest p = 0,15 auf 24
    Paaren, sieben davon mit umgekehrtem Vorzeichen). Deshalb taugt die
    Spalte als Vergleich und nicht als Ersatz; tabelle_t8_methionin
    stellt beide gegeneinander.

    Wie: jeder Sequenz wird ein M vorangestellt. Macrel entfernt
    genau eines, bewertet also exakt das Original, gleichgueltig ob
    es mit M beginnt:

        geschickt M + KWLKIALR...   ->  bewertet KWLKIALR...
        geschickt M + MKWLKIALR...  ->  bewertet MKWLKIALR...

    Eigene Spalten und eigener name, damit beide Varianten
    nebeneinander in einer Tabelle stehen koennen und der Score-Cache
    sie nicht verwechselt.
    """

    name = "macrel_roh"
    columns = ["p_macrel_roh", "p_hemo_macrel_roh"]

    SPALTEN_MAP: ClassVar[dict[str, str]] = {
        "Access": "id",
        "AMP_probability": "p_macrel_roh",
        "Hemolytic_probability": "p_hemo_macrel_roh",
    }

    def _fasta_sequenzen(self, teil: list[str]) -> list[str]:
        """Ein M voranstellen, das Macrel wieder entfernt."""
        return ["M" + seq for seq in teil]


class AMPlifyScorer(SubprocessScorer):
    """AMPlify: Bi-LSTM mit Attention, Sensitivitaet
    auf AMPScanner-Niveau.

    CLI: `AMPlify -m balanced -s <fasta> -od <dir> -of tsv`. Referenz:
    https://github.com/BirolLab/AMPlify (frueher bcgsc/AMPlify)

    Alles Folgende ist am Quellcode von v2.0.1 abgelesen
    (src/AMPlify.py), weil die Dokumentation weder Dateinamen noch
    Spaltenkoepfe nennt und sich das Tool wegen seines Stacks (Python
    3.6, Keras 2.2.4, TensorFlow 1.10-1.12) nicht ohne Weiteres
    installieren laesst.

    Die Ausgabedatei ist zeitgestempelt:

        out_name = 'AMPlify_' + model + '_results_' +
        strftime('%Y%m%d%H%M%S')

    Ein fester Dateiname ist damit unmoeglich, es wird gesucht. -m wird
    trotz Default explizit gesetzt, damit der Modellteil des Namens
    bekannt ist und der Lauf reproduzierbar bleibt.

    Spalten (tabulatorgetrennt, keine Kommentarzeile):

        Sequence_ID  Sequence  Length  Charge  Probability_score
        AMPlify_log_scaled_score  Prediction

    p_amplify ist Probability_score, NICHT der log-skalierte Score.
    Beide stehen in der Datei, die Umrechnung ist unnoetig; der
    Zusammenhang ist log_score = -10 * log10(1 - p), die dokumentierte
    Schwelle 3,01 entspricht damit p = 0,5.

    Vier Verhaltensweisen aus dem Quellcode, die hier Code sind:

    1. Die FASTA-ID bleibt erhalten und die Sequenz wird unveraendert
       zurueckgeschrieben: AMPlify entfernt KEIN N-terminales
       Methionin, anders als Macrel. join_ueber bleibt trotzdem "id",
       gleiches Muster wie beim MacrelScorer und robust, falls sich das
       je aendert.
    2. Laengengate 2 bis 200 Residuen.
    3. Ungueltige Sequenzen werden nicht weggelassen, sondern mit "NA"
       beschriftet. Es kommen also immer alle Zeilen zurueck, und
       max_fehlend_anteil 0.0 ist hier keine scharfe Schranke, sondern
       eine Absicherung.
    4. Existiert die Zieldatei schon, schreibt AMPlify NICHTS und endet
       trotzdem mit Exitcode 0 ("Unable to save! File already
       existed!"). Deshalb raeumt _chunk_scoren() vor jedem Block auf;
       faellt die Datei dennoch aus, scheitert die Dateisuche laut.

    AMPlify hat kein --version. Die Version kommt deshalb aus `conda
    list`, und erst wenn das nichts liefert, aus dem Text von --help.
    """

    name = "amplify"
    columns = ["p_amplify"]
    env = "amp-amplify"
    # container_image bleibt ungesetzt, obwohl die Basisklasse es
    # unterstuetzt: der Scorer riefe srun innerhalb eines
    # sbatch-Skripts, und das scheitert auf dem genutzten Cluster. Der
    # Eval-Lauf ist aber immer der sbatch-Fall. Beide Wege vergleicht
    # scripts/17_test_tools.py: die Werkzeugversion und damit die Zahlen
    # sind identisch, nur der Cache-Fingerprint unterscheidet sich. Env:
    # environment-amp-amplify.yml.
    container_image = None
    CONTAINER_RUECKFALL: ClassVar[str] = (
        "quay.io#biocontainers/amplify:2.0.1--py36hdfd78af_2"
    )
    binary = "AMPlify"
    version_flag = "--help"     # --version existiert nicht
    join_ueber = "id"
    ziel_anlegen = True         # AMPlify legt -od nicht selbst an
    min_len = 2                 # Laengengate des Tools
    max_len = 200               # Laengengate des Tools

    SPALTEN_MAP: ClassVar[dict[str, str]] = {
        "Sequence_ID": "id",
        "Probability_score": "p_amplify",
    }

    # Der Zeitstempel macht den Namen unvorhersagbar, das Praefix nicht.
    DATEI_MUSTER: ClassVar[tuple[str, ...]] = (
        "AMPlify_*_results_*.tsv", "AMPlify_*_results_*.txt", "*.tsv",
    )

    MODELL: ClassVar[str] = "balanced"      # oder "imbalanced"

    def tool_version(self) -> str:
        """Im Containerbetrieb der Image-Tag, sonst conda list,
        dann --help.

        Der Tag "2.0.1--py36hdfd78af_2" ist als Versionsangabe besser
        als jede version-Ausgabe: er nennt Version und Build und kostet
        keinen Prozess. Ein `srun` nur zum Versionsabfragen wuerde einen
        Slurm-Job einreihen, und tool_version() haengt am fingerprint.
        """
        if self.container_image:
            return self.container_image.rsplit(
                ":", 1)[-1] or self.container_image
        schluessel = f"{type(self).__name__}:{getattr(self, 'env', '?')}"
        if schluessel in SubprocessScorer._versionen:
            return SubprocessScorer._versionen[schluessel]
        aus_conda = self._version_aus_conda("amplify")
        if aus_conda:
            SubprocessScorer._versionen[schluessel] = aus_conda
            return aus_conda
        return super().tool_version()

    def build_command(self, fasta: Path, out: Path) -> list[str]:
        """`AMPlify -m <modell> -s <fasta> -od <dir> -of tsv`.

        Mit container_image derselbe Aufruf, aber in einem
        Pyxis-Container und mit uebersetzten Pfaden. Das
        Arbeitsverzeichnis ist fasta.parent, _chunk_scoren() legt FASTA
        und Ausgabeordner beide direkt dorthin.
        """
        arbeit = Path(fasta).parent
        if self.container_image:
            eingabe = self._im_container(fasta, arbeit)
            ausgabe = self._im_container(out, arbeit)
        else:
            eingabe, ausgabe = str(fasta), str(out)

        args = (
            self.binary or self.name,
            "-m", self.MODELL,
            "-s", eingabe,
            "-od", ausgabe,
            "-of", "tsv",
        )
        if self.container_image:
            return self._srun_container(*args, arbeit=arbeit)
        return self._conda_run(*args)

    def parse_output(self, out: Path) -> pd.DataFrame:
        """Zeitgestempelte Ergebnisdatei im Ausgabeverzeichnis finden
        und lesen.

        "NA" wird von pandas als NaN gelesen, ungueltige Sequenzen
        landen damit automatisch als NaN-Zeile -> genau das, was
        score() verlangt.
        """
        datei = self._ergebnisdatei(Path(out))
        roh = pd.read_csv(datei, sep="\t")

        fehlen = [s for s in self.SPALTEN_MAP if s not in roh.columns]
        if fehlen:
            raise RuntimeError(
                f"{self.name}: In {datei.name} fehlen die Spalten {fehlen}. "
                f"Vorhanden: {list(roh.columns)}. Wenn AMPlify die Koepfe "
                f"umbenannt hat, SPALTEN_MAP in {type(self).__name__} "
                f"anpassen."
            )
        return roh[list(self.SPALTEN_MAP)].rename(columns=self.SPALTEN_MAP)

    def _ergebnisdatei(self, ordner: Path) -> Path:
        """Juengste Datei im Ordner, die auf eines der
        DATEI_MUSTER passt.

        Nach Aenderungszeit sortiert und nicht alphabetisch:
        Der Zeitstempel im Namen sortiert zwar meist richtig,
        aber darauf zu bauen waere eine unnoetige Annahme.
        """
        if not ordner.is_dir():
            raise RuntimeError(
                f"{self.name}: {ordner} ist kein Verzeichnis. Hat AMPlify "
                f"ueberhaupt geschrieben?"
            )
        for muster in self.DATEI_MUSTER:
            treffer = sorted(
    ordner.glob(muster),
     key=lambda p: p.stat().st_mtime)
            if treffer:
                return treffer[-1]
        vorhanden = sorted(p.name for p in ordner.iterdir())
        raise RuntimeError(
            f"{self.name}: keine Ergebnisdatei in {ordner} gefunden. Gesucht "
            f"wurde nach: "
            f"{list(self.DATEI_MUSTER)}, vorhanden ist: "
            f"{vorhanden}. AMPlify schreibt nichts und endet trotzdem mit 0, "
            f"wenn die Zieldatei schon existiert."
        )


class AntiBP3Kopf(SubprocessScorer):
    """Ein Gram-Kopf von AntiBP3. Nicht direkt benutzen, nur
    ueber AntiBP3Scorer.

    AntiBP3 1.3 bewertet pro Aufruf genau eine Bakterienklasse (-s
    {1,2,3}), also ist jeder Kopf ein eigener Scorer. Drei davon
    komponiert AntiBP3Scorer.

    Args:
        kopf: "gp", "gn" oder "gv".
        env: Conda-Umgebung des Tools.
    """

    S_WERT: ClassVar[dict[str, int]] = {"gp": 1, "gn": 2, "gv": 3}
    CSV_SPALTEN: ClassVar[list[str]] = [
        "Seq ID", "Sequence", "ML Score", "Prediction"]

    min_len = 8    # darunter: sys.exit() im Tool, toetet den ganzen Aufruf
    max_len = 50   # darueber: lenchk kuerzt stillschweigend auf 50

    # Das Tool schreibt eine CSV-Datei, kein Verzeichnis, und
    # scheitert auch mit Exitcode 0. Geprueft wird deshalb die Datei,
    # nicht der Exitcode.
    ziel_name = "out.csv"
    ziel_ist_ordner = False
    exitcode_pruefen = False

    def __init__(self, kopf: str, env: str = "amp-antibp3") -> None:
        if kopf not in self.S_WERT:
            raise ValueError(
                f"kopf muss aus {sorted(self.S_WERT)} sein, war {kopf!r}.")
        self.kopf = kopf
        self.env = env
        self.name = f"antibp3_{kopf}"
        self.columns = [f"p_antibp3__{kopf}"]

    def tool_version(self) -> str:
        """Version aus der Umgebung lesen: antibp3 hat kein version."""
        if self.env not in self._versionen:
            cmd = self._conda_run(
                "python", "-c",
                "import importlib.metadata as m; print(m.version('antibp3'))",
            )
            proc = self._run(cmd, pruefen=False, cwd=Path.cwd())
            v = (proc.stdout or "").strip(
            ).splitlines()[-1] if proc.stdout else ""
            if not v:
                raise RuntimeError(
                    f"Toolversion nicht lesbar (env {self.env!r}). Laeuft "
                    f"`conda run -n {self.env} antibp3 -h`? "
                    f"stderr: {(proc.stderr or '')[-300:]}"
                )
            self._versionen[self.env] = self._dateiname_tauglich(v)
        return self._versionen[self.env]

    def build_command(self, fasta: Path, out: Path) -> list[str]:
        # -d 2 ist zwingend: Default 1 gibt nur positive Peptide aus
        # und fehlende Zeilen brechen den Join.
        # (Dasselbe wie keep-negatives bei Macrel,
        # derselbe Fehler bei einem anderen Werkzeug.)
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
        df = df.rename(
    columns={
        "Sequence": "sequence",
         "ML Score": self.columns[0]})
        df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
        # "Prediction" wird verworfen: die Ja/Nein-Entscheidung faellt
        # zentral in VoteRule, nicht je Tool mit je eigener Schwelle.
        return df[["sequence", self.columns[0]]
            ].drop_duplicates(subset="sequence")


class AntiBP3Scorer(Scorer):
    """AntiBP3: Vote plus Gram-Aufloesung.

    Abgestimmt wird mit EINEM benannten Kopf (GV).
    Die drei Koepfe werden bewusst nicht zu einer Stimme verrechnet:

    1. Eine Stimme im Panel braucht einen Klassifikator mit publiziertem
       Arbeitspunkt (AntiBP3: 91,8 % Sensitivitaet bei 6,0 %
       Falschpositiven). Jede Kombination dreier Koepfe erzeugt einen
       vierten, uncharakterisierten Klassifikator.
    2. Alle drei Koepfe lesen DENSELBEN Feature-Vektor:
    feature_gen(df1, 8)
       baut genau ein terminales Binaerprofil, das an
       modelRF_GP_aabNC.pkl, modelRF_GN_aabNC.pkl und
       modelSVC_GV_aabNC.pkl geht. Ihre Fehler sind damit maximal
       korreliert; eine interne Mehrheit braechte nach der
       Condorcet-Logik nahezu nichts und gaebe AntiBP3 faktisch
       dreifaches Gewicht im Panel.

    GP und GN liefern ausschliesslich das deskriptive Gram-Label.

    Erzeugte Spalten:
        p_antibp3                      Stimme (= GV-Kopf)
        p_antibp3__gp/__gn/__gv        die drei Wahrscheinlichkeiten
        gram_antibp3                   pos/neg/var, argmax ueber die Koepfe
        flag_antibp3_overlap           True bei Laenge < 16

    Die drei Koepfe sind nicht vergleichbar kalibriert: GV liegt
    deutlich hoeher als GP und GN. Das argmax-Label gram_antibp3 ist
    dadurch praktisch eine Funktion von p_antibp3__gv allein. Weil alle
    drei Wahrscheinlichkeiten gecacht werden, ist die Regel jederzeit
    ohne Neuberechnung aenderbar.

    flag_antibp3_overlap: ab 16 Resten sind N- und C-terminales Fenster
    disjunkt, darunter ueberlappen sie und die mittleren Reste gehen
    doppelt in die Eingabe. Das Modell kann das nicht erkennen: kein
    Fehler, kein Hinweis, ein normal aussehender Score.
    """

    name = "antibp3"
    KOEPFE: ClassVar[tuple[str, ...]] = ("gp", "gn", "gv")
    VOTE_KOPF: ClassVar[str] = "gv"
    GRAM_LABEL: ClassVar[dict[str, str]] = {
        "gp": "pos", "gn": "neg", "gv": "var"}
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

    def gate_gruende(self, sequences: Sequence[str]) -> dict[str, int]:
        """Durchreichen: alle drei Koepfe haben dasselbe Gate (L 8-50)."""
        return self.koepfe[self.VOTE_KOPF].gate_gruende(sequences)

    def score(self, sequences: Sequence[str]) -> pd.DataFrame:
        seqs = [(s or "").strip().upper() for s in sequences]
        if not seqs:
            return pd.DataFrame({c: []
                                for c in self.columns}, columns=self.columns)

        # Jeder Kopf liefert schon len(seqs) Zeilen in Eingabereihenfolge,
        # also genuegt spaltenweises Zusammenfuegen.                 (n, 3)
        p = pd.concat([self.koepfe[k].score(seqs)
                      for k in self.KOEPFE], axis=1)
        vollstaendig = p.notna().all(axis=1)                      #  (n,) bool

        erg = pd.DataFrame(index=range(len(seqs)))
        erg["p_antibp3"] = p[f"p_antibp3__{self.VOTE_KOPF}"]
        for k in self.KOEPFE:
            erg[f"p_antibp3__{k}"] = p[f"p_antibp3__{k}"]

        # Label nur fuer vollstaendige Zeilen: idxmax auf einer reinen
        # NaN-Zeile ist nicht definiert.
        label = pd.Series(pd.NA, index=erg.index, dtype=object)
        if bool(vollstaendig.any()):
            gewinner = p.loc[vollstaendig].idxmax(
                axis=1).str.rsplit("__", n=1).str[-1]
            label.loc[vollstaendig] = gewinner.map(self.GRAM_LABEL)
        erg["gram_antibp3"] = label

        # "boolean" (nullable) statt bool: Gate-Zeilen sind weder True
        # noch False, sondern nicht bewertet und isna() muss das
        # sehen, weil Evaluator._score_missing darueber entscheidet,
        # ob eine Zeile in den Cache darf. Ein float64-Rahmen nimmt
        # ausserdem unter pandas 3 kein bool mehr an (TypeError statt
        # stillem Umtypen).
        laengen = np.array([len(s) for s in seqs])
        flag = pd.Series(pd.NA, index=erg.index, dtype="boolean")
        flag.loc[vollstaendig] = laengen[vollstaendig.to_numpy()
                                                               ] < self.OVERLAP_LEN
        erg["flag_antibp3_overlap"] = flag

        return erg[self.columns]


# === 3 Sicherheits-Familie: "Ist es toxisch?" ===

class HemoPIScorer(SubprocessScorer):
    """HemoPI2, Random-Forest-Modell.

    Polaritaet ist umgekehrt: ein hoher Wert ist ein
    Ausschlussgrund, kein Beleg. Gehoert deshalb in einen eigenen
    Vote, nie in den AMP-Vote.

    Modellwahl -m 1 (Random Forest auf kompositionellen Deskriptoren):
    -m 3 (ESM2-t6) und -m 4 (ESM+MERCI, der DEFAULT des Tools) sitzen
    laut Model/config.json auf facebook/esm2_t6_8M_UR50D auf
    (num_hidden_layers 6, hidden_size 320). Das ist genau der
    Checkpoint, in dem Aguirre Small diffundiert und ueber dessen
    lm_head Small dekodiert. Damit waere Small von einem Klassifikator
    bewertet, der auf seinem eigenen Encoder aufsitzt, und Big nicht.
    Dieselbe Asymmetrie, die auch bei der ESM-PPPL vermieden wird (siehe
    ESMPseudoPerplexityScorer). -m 1 ist symmetrisch. Der Effekt waere
    schwaecher als bei der PPPL, weil das ESM-Modell die fertige Sequenz
    liest und nicht Smalls Latents: geteilt ist die Repraesentation,
    nicht das Ziel.

    Laengengrenzen (AntiBP3 1.3, HemoPI2 wie installiert):
      L = 1, 2  Abbruch. composition_calculate.py rechnet die
                Tripeptid-Komposition als count / (len(seq) - 2), bei L
                = 2 also eine Division durch Null. Eine solche Sequenz
                im Batch erzeugt keine Ausgabedatei (FileNotFoundError
                auf ctc_output2), der ganze Aufruf liefert nichts, dies
                aber ohne stille Verschiebung.
      L >= 3    liefert Werte.
      L > 40    lenchk kuerzt stillschweigend auf die ersten 40 Reste.

    Das Tool laedt beim Import ein ESM-Modell (from_pretrained auf
    Modulebene), auch bei -m 1. Kostet Startzeit, aendert kein Ergebnis,
    aber das Env braucht pytorch, obwohl hemopi2 es nicht deklariert.

    Referenz: Rathore et al. 2025, Commun Biol.
    https://webs.iiitd.edu.in/raghava/hemopi2/
    """

    name = "hemopi"
    columns = ["p_hemo_hemopi"]
    env = "amp-hemopi"

    min_len = 3    # darunter ZeroDivisionError, der ganze Aufruf liefert nichts
    max_len = 40   # darueber kuerzt lenchk auf die ersten 40 Reste

    ziel_name = "out.csv"
    ziel_ist_ordner = False
    exitcode_pruefen = False    # ruft intern os.system() und ignoriert Rueckgaben

    MODELL: ClassVar[int] = 1              # 1 = Random Forest
    TOOL_SCHWELLE: ClassVar[float] = 0.46  # Default des Tools fuer RF
    CSV_SPALTEN: ClassVar[list[str]] = [
        "SeqID", "Sequence", "ML Score", "Prediction"]

    def tool_version(self) -> str:
        if self.env not in self._versionen:
            cmd = self._conda_run(
                "python", "-c",
                "import importlib.metadata as m; print(m.version('hemopi2'))",
            )
            proc = self._run(cmd, pruefen=False, cwd=Path.cwd())
            v = (proc.stdout or "").strip(
            ).splitlines()[-1] if proc.stdout else ""
            if not v:
                raise RuntimeError(
                    f"Toolversion nicht lesbar (env {self.env!r}). "
                    f"stderr: {(proc.stderr or '')[-300:]}"
                )
            self._versionen[self.env] = self._dateiname_tauglich(v)
        # Modellnummer in den Fingerprint: ein Wechsel auf -m 3 bekommt
        # dadurch eine eigene Cache-Datei, statt stillschweigend die
        # alten Zahlen zu liefern.
        return f"{self._versionen[self.env]}-m{self.MODELL}"

    def build_command(self, fasta: Path, out: Path) -> list[str]:
        # -wd ist bei HemoPI2 Pflicht (required=True), anders als
        # bei AntiBP3.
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
        df = df.rename(
    columns={
        "Sequence": "sequence",
         "ML Score": self.columns[0]})
        df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
        return df[["sequence", self.columns[0]]
            ].drop_duplicates(subset="sequence")


# === 4 Platzhalter ===

class DummyVoteScorer(Scorer):
    """Deterministischer Unsinn in Vote-Form, wie DummyAPEXBackend.

    Zweck: VoteRule, AgreementMatrix und report.py bauen und testen,
    ohne vier Conda-Umgebungen zu installieren. Seed aus
    sha1(sequence), damit dieselbe Sequenz immer denselben Wert
    bekommt. Die Werte haben keine biologische Bedeutung. Ein Durchlauf
    hiermit prueft nur die Verrohrung.

    Args:
        spalten: welche Vote-Spalten simuliert werden sollen.
        p_positiv: Zielanteil Positiver, damit Konsensstufen ueberhaupt
            unterschiedlich ausfallen.
    """

    name = "dummy_vote"

    def __init__(
        self,
        spalten: Sequence[str] = ("p_macrel", "p_amplify", "p_antibp3"),
        p_positiv: float = 0.6,
    ) -> None:
        self.columns = list(spalten)
        self.p_positiv = p_positiv

    @property
    def fingerprint(self) -> str:
        return f"{self.name}-p{self.p_positiv:.2f}-{'_'.join(self.columns)}"

    def score(self, sequences: Sequence[str]) -> pd.DataFrame:
        out = np.empty((len(sequences), len(self.columns)))
        for r, seq in enumerate(sequences):
            seed = int(hashlib.sha1(seq.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            # Beta um p_positiv herum: korreliert zwischen den
            # Spalten, weil derselbe Seed. Das ahmt echte Tools besser
            # nach als iid.
            basis = rng.beta(2.0, 2.0 * (1 - self.p_positiv) / self.p_positiv)
            out[r] = np.clip(basis +
     rng.normal(0, 0.12, len(self.columns)), 0, 1)
        return pd.DataFrame(out, columns=self.columns)
