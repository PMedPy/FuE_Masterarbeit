# Herkunft der Dateien in `data_tracked/`

**Verhältnis zu `QUELLEN.md`:** Die beiden Dateien beantworten verschiedene
Fragen und überschneiden sich nicht.

- `QUELLEN.md` — **woher die Rohdaten kommen**: Endpunkt beziehungsweise
  Downloadseite, Version, Abrufdatum, SHA256, Trefferzahlen, Lizenz,
  Parserfallen. Das ist die Datei für den Methodenteil und für die
  Veröffentlichungsfrage.
- diese Datei — **welcher Code welche Datei aus welchem Eingang gebaut hat**.
  Ein Index über das Verzeichnis, damit in drei Monaten keine Datei
  unzuordenbar herumliegt.

Für die Bewertungsmengen gibt es dasselbe unter `splits/HERKUNFT_SPLITS.md`.

---

## `data_tracked/extern/` — Datenbankauszüge

Alle erzeugt von `scripts/14_eval_external_data.py`, Abschnitte 1 und 2.
Rohdaten untracked unter `data/cache/DBs/<db>/`.

| Datei | Zeilen | erzeugt von | Inhalt |
|---|---|---|---|
| `dbaasp_messungen.csv` | 40 725 | `extern.dbaasp.parse_messungen(nur_messgroesse="MIC")` | gemessene MICs, eine Zeile je (Sequenz, Spezies, Medium); 4 195 Peptid-IDs, 3 799 eindeutige Sequenzen |
| `dramp_novelty.csv` | 11 485 | `extern.dramp.baue_novelty_csv(general)` | eindeutige Sequenzen aus DRAMP general, nur als Novelty-Referenz |
| `dramp_patent_novelty.csv` | — | `extern.dramp.baue_novelty_csv(df=lade_patent())` | dasselbe für den Patentsatz, siehe Lizenzhinweis unten |
| `dramp_vergleich.csv` | 2 808 | `extern.dramp.baue_vergleich_csv(general)` | nur saubere, unmodifizierte Einträge mit lesbarer MIC; 843 eindeutige Sequenzen |
| `apd_novelty.csv` | 3 306 | `extern.apd.baue_novelty_csv()` | APD6-Natural-Subset, keine MICs |
| `amps_bekannt.csv` / `.fasta` | 41 791 | `extern.referenz.baue_novelty_referenz(mit_patent=True)` | Vereinigung aller vier Quellen, speist `max_ident_bekannt` |

### Zwei DRAMP-CSVs aus einer Datei

Novelty und Prädiktorenvergleich brauchen verschiedene Filter: für Novelty
zählt jede bekannte Sequenz, für den Vergleich nur saubere, unmodifizierte mit
lesbarer MIC. Deshalb zwei Ausgänge aus demselben `lade_general()`.

### `amps_bekannt` — mit Patentsatz

41 791 Sequenzen. **Ohne** den Patentsatz wären es 26 853, und die Referenz
deckte nur 53,3 % von Torres' Trainingssequenzen ab statt 99,6 % — die Neuheit
unserer Generate wäre damit systematisch überschätzt.

Der Patentsatz wurde **nachträglich und absichtlich** dazugenommen, weil er
einen großen Teil des DRAMP-Bestands ausmacht und die Novelty-Referenz ohne
ihn zu klein bleibt.

**`QUELLEN.md` ist an dieser Stelle veraltet.** Der DRAMP-Abschnitt dort sagt
noch, die Patent-AMPs seien "hier **nicht** enthalten und dürfen auch nicht
nachträglich dazugelegt werden". Das beschreibt den Stand vor dem Nachziehen.
Für die Rechnung belanglos, für eine Veröffentlichung nicht: DRAMP verlangt
für die Patent-AMPs eine Autorisierung, und ob sie vorliegt, gehört mit Datum
nach `QUELLEN.md` und in Abschnitt D von
`notizen/veroeffentlichung_checkliste.md`.

---

## `data_tracked/eval_sets/` — Prädiktorenvergleich

| Datei | erzeugt von | Inhalt |
|---|---|---|
| `tool_val.csv` | `extern.tool_val.baue_tool_val()`, Skript 14, Abschnitt 7 | gemessene MICs aus DBAASP und DRAMP, eine Zeile je (Sequenz, Spezies) |
| `tool_val_ania.fasta` | `extern.tool_val.schreibe_ania_fasta()` | Eingabe für das ANIA-Webtool |
| `ania_preds.csv` | **von Hand**: ANIA-Webtool | ANIA-Ausgabe, erwartete Kopfzeile `ID,Sequence,Sequence Length,E. coli,S. aureus,P. aeruginosa` |
| `tool_val_vorhersagen.csv` | `scripts/15_APEX_vs_ANIA.py` | gemessene MICs neben den Vorhersagen von APEX und ANIA |

**ANIA ist eine Weboberfläche** und lässt sich nicht aus dem Skript aufrufen.
Ohne `ania_preds.csv` kann Skript 15 nicht starten. ANIA gibt **log MIC** aus,
nicht MIC; `ergaenze_ania` rechnet mit `log_basis=10` zurück.

---

## `data_tracked/` — Artefakte der Datenpipeline

Aus den Skripten 01 bis 04. Die IN/OUT-Kopfzeilen dort sind maßgeblich.

| Datei | erzeugt von | Inhalt |
|---|---|---|
| `torres_train_sequences.csv` | Torres-Repo, `note/eval/train_eval.csv`, direkt übernommen | 19 670 Sequenzen. **Keine gemessenen MICs**, sondern Prädiktorausgaben (11 APEX-Stämme, HydrAMP, ProGen2-PPL) |
| `torres_cellbiomaterial.csv` | Torres-Repo, direkt übernommen | die rund 50 000 Sequenzen, die Torres mit seinem Denoiser generiert und im Paper untersucht hat — mit seinen eigenen APEX-MICs und ppl-Werten |
| `torres_train.fasta` | Torres-Repo, direkt übernommen (kein Skript) | 19 670 Sequenzen: die Trainingsdaten, die Torres benutzt hat und die auch wir benutzen. Default von `cfg.amp_referenz_fasta` |
| `split_t075.csv` | `scripts/03_make_split.py` | `id, cluster, split` für 19 384 Sequenzen. Kantenschwelle 0,75, Verhältnis 80/10/10, greedy, Seed 0 |
| `cluster_treshold_table.csv` | eines der Clustering-Notebooks zu `torres_train` (Vorarbeit zu Skript 02/03) | Clustergrößen über verschiedene Identitätsschwellen — die Grundlage für die Wahl von 0,75 |
| `standards_esm2_t6_8M_UR50D_L50.csv` | `scripts/04_standardize.py` | `dim, mean, std` über die Trainingsresiduen, 320 Dimensionen |
| `standards_esm2_t33_650M_UR50D_L50.csv` / `.json` | `scripts/04_standardize.py` | dasselbe für 1 280 Dimensionen; die JSON hält n_sequences = 15 507, n_residues = 331 383 |
| `standards_650M.csv` | `nb/standardize_statistics.ipynb` | Vorläufer der langnamigen Fassung, siehe unten |
| `standards_8M.csv` | Notebook-Fassung, **wird noch gelesen** | siehe unten |

### Die Standardisierungsstatistiken sind Teil der Datendefinition

Einmal berechnet, abgespeichert, beim Training **und** beim Sampling als feste
Konstanten verwendet. Nur so ist die Transformation umkehrbar: ein generiertes
Embedding muss mit genau diesen Werten zurücktransformiert werden
(x = sigma · x_norm + mu). Ein vertauschter Satz fällt nicht durch einen
Fehler auf, sondern durch schlechtere Sequenzen.

### `standards_8M.csv` und `standards_650M.csv` — die Notebook-Fassungen

Beide stammen aus der Zeit vor `04_standardize.py`, als die Statistiken noch
im Notebook gerechnet wurden. **Das Paket liest sie nicht**: `aguirre` geht
ausschließlich über `helpers.standards_path()`, also über den langen Namen
`standards_{esm_model_name}_L{pep_max_len}.csv`.

- `standards_650M.csv` wurde von `nb/standardize_statistics.ipynb` geschrieben
  (dort als `STANDARS_PATH`, mit Tippfehler). Sie ist **nicht** byte-identisch
  mit der langnamigen Fassung: die Werte stimmen nur auf etwa acht
  signifikante Stellen überein (0,011195471121729235 gegen
  0,011195471037900282). Das ist Gleitkomma-Rauschen aus einer anderen
  Summationsreihenfolge — dieselbe Größe, zweimal unabhängig gerechnet, kein
  inhaltlicher Unterschied.
- `standards_8M.csv` ist byte-identisch mit der langnamigen Fassung, wird aber
  **von zwei Notebooks noch aktiv gelesen**: `nb/build_embeddings.ipynb` und
  `nb/noise_scheduler_test.ipynb`.

**Nicht einfach löschen.** Die beiden Notebooks brechen sonst. Der saubere Weg
wäre, sie auf `helpers.standards_path(cfg)` umzustellen und die kurzen Namen
danach zu entfernen — dann gibt es nur noch eine Fassung je Modell, und die
trägt Modellname und Länge im Dateinamen. Solange das nicht passiert, gilt:
für alles, was in die Ausarbeitung geht, zählt die **langnamige** Fassung.
