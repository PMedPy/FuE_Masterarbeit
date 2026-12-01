# FuE_Masterarbeit — Latente Diffusion für antimikrobielle Peptide

Diffusionsmodell im ESM-2-Embeddingraum zur De-novo-Generierung antimikrobieller
Peptide (AMPs), aufgebaut nach Torres et al. und um ein Konsens-Panel zur
Modellbewertung erweitert.

Python-Paket: `wrath_of_god/src/aguirre/`, installiert über `pip install -e .`
aus `wrath_of_god/`.

> **Status dieser Datei.** Angelegt am 2026-12-01, zunächst nur mit dem
> Abschnitt zu den externen Scorern. Noch zu ergänzen: Projektüberblick,
> Datenherkunft, Trainings- und Sampling-Pipeline, Skriptreihenfolge
> `01_`–`15_`, Cluster-Betrieb.

---

## Umgebungen

| Umgebung | Datei | Zweck |
|---|---|---|
| `fue-amp` | `environment.yml` | Alles Eigene: Training, Sampling, Evaluation, Notebooks |
| `amp-antibp3` | `environment-amp-antibp3.yml` | Nur das Fremdtool AntiBP3 |
| `amp-hemopi` | `environment-amp-hemopi.yml` | Nur das Fremdtool HemoPI2 |

Fremdtools bekommen eigene Umgebungen und werden **per Subprozess** aufgerufen,
nie importiert — dieselbe Regel gilt im Projekt schon für `mmseqs2` und APEX.
Der Aufruf läuft über `conda run -n <env>`. Die Umgebungsnamen stehen
derzeit als Klassenattribute in den Scorern; sie nach `Config` zu
verschieben ist ein offenes TODO (siehe Dateikopf von `panel/external.py`).

Anlegen (je Maschine einmal, auf dem Cluster auf dem **Login**-Knoten, weil der
Rechenknoten kein Netz hat):

```bash
conda env create -f environment-amp-antibp3.yml
conda env create -f environment-amp-hemopi.yml

conda run -n amp-antibp3 python -c "import sklearn; print(sklearn.__version__)"   # 1.2.2
conda run -n amp-hemopi  python -c "import sklearn; print(sklearn.__version__)"   # 1.3.1
conda run -n amp-antibp3 antibp3 -h | head -3
conda run -n amp-hemopi  hemopi2_classification -h | head -3
```

Platzbedarf: `amp-antibp3` etwa 250 MB, `amp-hemopi` etwa 1–2 GB (torch).

**Nicht** `antibp3`, `hemopi2` oder `scikit-learn=1.2.2` in `fue-amp`
installieren: der sklearn-Pin zieht `numpy<2` nach und beschneidet damit die
Umgebung, in der PyTorch, transformers und ProGen2 laufen.

**Abweichung, bewusst:** installiert ist pandas 3.0.6, während
`environment.yml` noch `pandas>=2.2,<3` pinnt (gebraucht für `to_parquet`).
Der Pin in der YAML sollte an die Realität angepasst werden, damit ein
Neuaufbau der Umgebung dieselbe Version ergibt. Praktische Folge von pandas 3:
das Schreiben eines Strings oder eines `bool` in eine `float64`-Spalte wird
nicht mehr stillschweigend durch Umtypen aufgelöst, sondern mit `TypeError`
abgelehnt — nicht-numerische Spalten brauchen ihren Typ vorher.

---

## Externe Scorer im Panel

Das Konsens-Panel (`src/aguirre/panel/`) bewertet die generierte Rohmenge
ungefiltert (Branch A). Spezifikation: `claude/eval_panel_spec.md`.

### AntiBP3

Eines der drei stimmberechtigten Vote-Tools, neben Macrel und AMPlify.
Liefert zusätzlich die Gram-Auflösung.

* Bajiya N, Choudhury S, Dhall A, Raghava GPS (2024). *AntiBP3: A Method for
  Predicting Antibacterial Peptides against Gram-Positive/Negative/Variable
  Bacteria.* Antibiotics 13(2):168.
  <https://doi.org/10.3390/antibiotics13020168>
* Webserver: <https://webs.iiitd.edu.in/raghava/antibp3/>
* Quellcode: <https://github.com/raghavagps/AntiBP3> ·
  PyPI: <https://pypi.org/project/antibp3/>
* Verwendet: `antibp3` 1.3 (PyPI), Job 1 (Predict)

#### Erzeugte Spalten

| Spalte | Inhalt |
|---|---|
| `p_antibp3` | Wahrscheinlichkeit des **gram-variablen** Kopfes; dies ist die Stimme |
| `p_antibp3__gp` | Wahrscheinlichkeit gram-positiv |
| `p_antibp3__gn` | Wahrscheinlichkeit gram-negativ |
| `p_antibp3__gv` | Wahrscheinlichkeit gram-variabel (identisch zu `p_antibp3`) |
| `gram_antibp3` | `pos` / `neg` / `var` — argmax über die drei Köpfe |
| `flag_antibp3_overlap` | `True`, wenn Länge < 16 (siehe Limitierungen) |

`is_amp` entsteht **nicht** hier, sondern ausschließlich in `VoteRule`.

#### Aufbau: drei Köpfe, eine Stimme

AntiBP3 ist kein Mehrklassen-Klassifikator, sondern **drei unabhängig
trainierte Binärklassifikatoren** mit je eigener Schwelle (0,50 GP / 0,45 GN /
0,51 GV). Die CLI bewertet pro Aufruf genau eine Klasse (`-s {1,2,3}`); ein
Lauf besteht daher aus drei Subprozessen.

Abgestimmt wird mit **einem** benannten Kopf (GV). Die drei Köpfe werden
bewusst *nicht* zu einer Stimme verrechnet:

1. Eine Stimme im Panel braucht einen Klassifikator mit publiziertem
   Arbeitspunkt (AntiBP3: 91,8 % Sensitivität bei 6,0 % Falschpositiven). Jede
   Kombination dreier Köpfe erzeugt einen vierten, uncharakterisierten
   Klassifikator.
2. Alle drei Köpfe lesen **denselben Feature-Vektor** — `feature_gen(df1, 8)`
   baut genau ein terminales Binärprofil, das an `modelRF_GP_aabNC.pkl`,
   `modelRF_GN_aabNC.pkl` und `modelSVC_GV_aabNC.pkl` geht. Ihre Fehler sind
   damit maximal korreliert; eine interne Mehrheit bringt nach der
   Condorcet-Logik nahezu nichts und gäbe AntiBP3 im Panel faktisch
   dreifaches Gewicht.

GP und GN liefern deshalb ausschließlich die deskriptive Gram-Auflösung.

---

#### Limitierungen von AntiBP3 (beim Berichten der Zahlen zu nennen)

**1. Score-Auflösung 0,01.** Die Ausgabe ist auf zwei Dezimalstellen gerundet
(`ML Score`). Das dämpft Cohens κ und Spearman ρ leicht und erzeugt an jeder
Schwelle echte Bindungen.

**2. Schwellenabweichung.** AntiBP3s eigene GV-Regel ist `> 0,51`, das Panel
verwendet einheitlich `> 0,50` für alle drei Vote-Tools. Betroffen ist genau
der Wert `p == 0,51`. Die Einheitlichkeit innerhalb des Panels wurde der Treue
zum Tool-Default vorgezogen; die Abweichung gehört ins `lauf_metadaten.json`.

**3. Harte Untergrenze 8 Reste — Prozessabbruch, nicht NaN.** Für Sequenzen
unter 8 Resten meldet `nct()` einen Fehler und ruft `sys.exit()`. Der Prozess
endet dabei mit **Exitcode 0** und schreibt **keine** Ausgabedatei. Ein
`returncode`-Test erkennt das nicht. Folgen:
* Das Längengate muss **vor** dem Schreiben der FASTA greifen. Eine einzige zu
  kurze Sequenz vernichtet den gesamten Chunk.
* Nach dem Aufruf wird geprüft, ob die Datei existiert und ob jede übergebene
  Sequenz zurückgekommen ist — unabhängig vom Rückgabewert.
* In unseren generierten Sets (je 50 000) liegen 2,6 % unter 8 Resten
  (`pep_min_len = 6` in der Config) und bekommen `p_antibp3 = NaN`.

**4. Stille Trunkierung über 50 Reste.** `lenchk()` kürzt längere Sequenzen auf
die ersten 50, ohne Hinweis. Der „C-Terminus" ist dann Position 42–50 des
Originals. Gate: `max_len = 50`. Für unsere Sets nicht bindend
(`pep_max_len = 50`), wohl aber für externe Referenzmengen —
`real_amps_test.csv` enthält 14,4 % Sequenzen über 50 Resten.

**5. Überlappendes Terminalprofil unter 16 Resten.** Das Feature ist
`seq[:8] + seq[-8:][::-1]`. Ab 16 Resten sind die Fenster disjunkt, darunter
überlappen sie, und die mittleren Reste gehen doppelt in die Eingabe. Beispiel
(L = 12): bei `ARIVRLCVGAAR` erscheinen die Reste 5–8 zweimal. Das Modell kann
das nicht erkennen — es sieht 16 unabhängige Positionen. Kein Fehler, keine
Warnung, ein normal aussehender Score.
**Betroffen sind 39,2 % unserer generierten Sequenzen** und 47,9 % von
`real_amps_test.csv`. Markiert durch `flag_antibp3_overlap`; beim Berichten ist
zu prüfen, ob sich die Verteilung von `p_antibp3` zwischen den Gruppen
unter und über 16 Resten unterscheidet.

**6. Coverage ist nicht 100 %.** Durch Gate 3 und 4 sowie nicht-kanonische
Zeichen (BJOUXZ) erhält ein Teil jedes Sets keinen Score. Mit
`VoteRule(nan_policy="incomplete")` heißt das `vote_complete = False` und
`is_amp = False`. Das effektive n des Panels ist die **Schnittmenge** der Gates
aller drei Vote-Tools, nicht die Setgröße. Die ausgeschlossenen Sequenzen sind
nicht zufällig, sondern die kürzesten — die Rate über `vote_complete`-Zeilen ist
daher nicht die Rate über das Set. Beide Zahlen gehören nach T1/T2.

**7. Versionspin, nicht Vorsicht.** `antibp3` 1.3 deklariert nur
`argparse, numpy, pandas` — **scikit-learn fehlt in den Abhängigkeiten**,
obwohl die Modelle sklearn-Pickles sind. Erforderlich ist
`scikit-learn==1.2.2`: ab 1.3 erwartet sklearn im Knoten-Array der
Entscheidungsbäume das Feld `missing_go_to_left`, das in den mitgelieferten
Pickles nicht existiert (`ValueError: node array from the pickle has an
incompatible dtype`). Geprüft und gescheitert: 1.6.1, 1.5.2, 1.3.2. Daraus
folgen `numpy<2` (ABI) und `pandas<3` sowie python 3.11 (keine Wheels für
sklearn 1.2.2 unter 3.12/3.13). Die Toolversion gehört deshalb in
`Scorer.fingerprint` — sonst liefert der Cache nach einem `pip install -U`
stillschweigend alte Zahlen.

**8. Temporärdateien mit festen Namen.** Das Tool legt `sam_input.csv`,
`tempfile_out` und UUID-Dateien im Arbeitsverzeichnis ab und räumt sie nicht
auf. Jeder Aufruf braucht ein **eigenes** Arbeitsverzeichnis, sonst
überschreiben sich die drei Gram-Aufrufe gegenseitig. Verzeichnisse liegen
unter `TMP_DIR` und werden nur bei Erfolg gelöscht — bei einem Fehlschlag
bleibt die FASTA zur Reproduktion stehen.

**9. Join über die Sequenz, nicht über die Zeilenposition.** Mit `-d 1`
(Default!) gibt das Tool nur positive Peptide aus; wir rufen immer `-d 2`.
Zusätzlich wird über die Spalte `Sequence` gejoint, nie über die Reihenfolge.

### HemoPI2

Das Tool der Familie **Sicherheit**. Polarität ist umgekehrt: ein hoher Wert
ist ein Ausschlussgrund, kein Beleg. Gehört deshalb in einen eigenen Vote, nie
in den AMP-Vote.

* Rathore et al. (2025). *Prediction of hemolytic peptides and their hemolytic
  concentration.* Communications Biology.
  <https://www.nature.com/articles/s42003-025-07615-w>
* Webserver: <https://webs.iiitd.edu.in/raghava/hemopi2/>
* Quellcode: <https://github.com/raghavagps/hemopi2> ·
  PyPI: <https://pypi.org/project/hemopi2/>
* Verwendet: `hemopi2` 1.3, `hemopi2_classification`, Job 1 (Predict),
  Modell 1 (Random Forest)

Nicht die ältere HemoPI-Version (Chaudhary et al. 2016,
<https://www.nature.com/articles/srep22843>): HemoPI2 ist auf 1 926
experimentell validierten hämolytischen Peptiden trainiert statt auf 552, und
das pip-Paket lässt sich über `importlib.metadata` versionieren, was für den
`fingerprint` nötig ist. Eine Anschlussfähigkeit an Torres besteht ohnehin
nicht — Torres nutzt kein Hämolyse-Tool und führt keine Modellbewertung durch,
nur Kandidatenscreening (Branch B).

#### Erzeugte Spalten

| Spalte | Inhalt |
|---|---|
| `p_hemo_hemopi` | Wahrscheinlichkeit 0–1, drei Dezimalstellen. Tool-Schwelle 0,46 |

#### Modellwahl: warum `-m 1`

HemoPI2 bietet vier Modelle: 1 Random Forest, 2 Hybrid1 (RF + MERCI),
3 ESM2-t6, 4 Hybrid2 (ESM + MERCI). **Der Default des Tools ist 4.**

Wir nutzen **`-m 1`**. Begründung: `Model/config.json` weist die Modelle 3 und
4 als `facebook/esm2_t6_8M_UR50D` aus (`num_hidden_layers` 6, `hidden_size`
320) — genau der Checkpoint, in dem Aguirre Small diffundiert und über dessen
`lm_head` Small dekodiert. Mit `-m 3` oder `-m 4` würde Small von einem
Klassifikator bewertet, der auf seinem eigenen Encoder aufsitzt, und Big nicht;
der Vergleich Small gegen Big wäre systematisch verzerrt. Das ist dieselbe
Asymmetrie, die Abschnitt 4.2 der Eval-Spezifikation für die ESM-PPPL
ausschließt.

Der Effekt ist schwächer als bei der PPPL: HemoPI2s ESM-Modell liest die
fertige Aminosäuresequenz, nicht Smalls Latents, und ist auf eine andere
Aufgabe feinjustiert. Geteilt ist die Repräsentation, nicht das Ziel. Die
Asymmetrie zwischen Small und Big bleibt trotzdem. `-m 1` arbeitet auf
kompositionellen Deskriptoren und ist für beide Varianten symmetrisch.

Nebeneffekt: `-m 1` und `-m 3` brauchen kein `perl`, die Hybridmodelle rufen
MERCI über `os.system(f"perl {merci} ...")`.

Die Modellnummer steht im `fingerprint` (`hemopi-v1.3-m1`), damit ein Wechsel
auf `-m 3` eine eigene Cache-Datei bekommt statt stillschweigend die alten
Zahlen zu liefern.

#### Limitierungen von HemoPI2

**1. Untergrenze L = 3, gemessen.** Es gibt keine Längenprüfung und keine
Fehlermeldung im Tool. `composition_calculate.py` rechnet die
Tripeptid-Komposition als `count / (len(seq) - 2)`; bei L = 2 ist das eine
Division durch Null. Gemessen am 2026-12-01: L = 1 und L = 2 brechen ab, ab
L = 3 kommen Werte. Eine solche Sequenz im Batch erzeugt **keine
Ausgabedatei** (`FileNotFoundError` auf `ctc_output2`) — der ganze Aufruf
liefert nichts. Das Gate muss deshalb vor dem Schreiben der FASTA greifen.
Immerhin scheitert es hart; eine stille Zeilenverschiebung tritt nicht auf
(eigens geprüft).

**2. Stille Trunkierung über 40 Resten.** `lenchk` kürzt auf die ersten 40, in
beiden Skripten. Das ist strenger als AntiBP3 (50) und strenger als
`cfg.pep_max_len` (50). Gate: `max_len = 40`.

**3. `os.system` statt `subprocess`, Rückgabewerte ignoriert.** Gilt für den
Perl-Aufruf und für `os.system(f'python3 … composition_calculate.py …')`.
Scheitert die Merkmalsberechnung, liest der nächste Schritt eine fehlende
Zwischendatei. Dieselbe Klasse wie AntiBP3s Exitcode 0: die Prüfung hängt am
Ergebnis, nicht am Rückgabewert.

**4. Positionelles Zusammensetzen im Tool.** `pd.concat([df_2, df1, mlres],
axis=1)` verbindet ID, Sequenz und Score über die Zeilenposition, nicht über
einen Schlüssel. Wir joinen über `Sequence` und prüfen die Vollständigkeit.

**5. Undeklarierte Abhängigkeit `pytorch`.** `hemopi2` 1.3 deklariert
`numpy, pandas, scikit-learn==1.3.1, transformers` — nicht torch. `import
torch` steht aber auf Modulebene, und Tokenizer sowie ESM-Modell werden
ebenfalls beim Import geladen (`hemopi2_classification.py` Zeile 86/87,
außerhalb jeder Funktion). Das gilt **auch für `-m 1`**: es gibt keinen
leichten Pfad. Folge: das Env braucht torch, und jeder Aufruf kostet
Ladezeit für ein Modell, das nicht benutzt wird. Große Chunks nutzen.

**6. stderr ist kein Fehlersignal.** Auf macOS schreibt torch dort
`NOTE: Redirects are currently not supported in MacOs`. Harmlos.

**7. Coverage.** Mit L 3–40 und ohne nicht-kanonische Zeichen:

| Set | HemoPI2 (3–40) | AntiBP3 (8–50) | Schnittmenge (8–40) |
|---|---|---|---|
| aguirre-small_50k | 91,9 % | 97,4 % | 89,3 % |
| ampdiffusion_650M_50k | 92,0 % | 97,4 % | 89,3 % |
| real_amps_test | 83,1 % | 76,5 % | 74,6 % |

Keiner der beiden Gates ist Teilmenge des anderen: HemoPI2 bewertet L 3–7,
die AntiBP3 verwirft, AntiBP3 bewertet L 41–50, die HemoPI2 verwirft. Das
effektive n ist die Schnittmenge, und für `real_amps_test` fällt ein Viertel
des Sets heraus.

**8. Schwellenempfindlichkeit — der wichtigste Vorbehalt beim Berichten.** In
einer Stichprobe von 100 Sequenzen aus `real_amps_test.csv` (65 bewertet) lag
der Median von `p_hemo_hemopi` bei **0,425** bei einer Schwelle von **0,46**.
Die Entscheidungsgrenze sitzt damit mitten in der Verteilungsmasse, und die
Rate (dort 46,2 %) verschiebt sich mit wenigen Hundertsteln Schwelle stark.
Für T6 heißt das: **Verteilung berichten (P2, ECDF mit Schwellen-Vertikale),
nicht nur die Rate.**

**9. Jede Rate braucht den train-AMP-Anker.** Viele natürliche, validierte
AMPs sind hämolytisch — Membranzerstörung ist derselbe Mechanismus, der
Bakterien tötet. Eine Hämolyse-Rate unserer generierten Sets ist nur gegen die
Rate der train-AMPs interpretierbar. Abschnitt 5 der Spezifikation gilt hier
vollständig. Und: „hämolytisch" ist eine Aussage über Erythrozyten, nicht über
Zytotoxizität allgemein.

### Reproduzierbarkeit

**AntiBP3** ist plattformunabhängig: identische Scores (alle 24 Werte eines
12-Sequenz-Tests) auf macOS/Apple Silicon und Linux/x86-64 mit denselben Pins,
geprüft am 2026-11-30.

**HemoPI2** wurde am 2026-12-01 auf macOS/Apple Silicon geprüft: die Werte der
`HemoPIScorer`-Klasse stimmen mit denen des direkten CLI-Aufrufs überein
(`VWLKVYWFK` 0,43; `FLAGKLIQEAIAKLK` 0,35). Ein Plattformvergleich fehlt, weil
`pytorch` in der Testumgebung auf Linux nicht verfügbar war.
