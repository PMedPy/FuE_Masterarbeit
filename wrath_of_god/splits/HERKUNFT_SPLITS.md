# Herkunft der Dateien in `splits/`

Dieses Verzeichnis enthält die **Bewertungsmengen** des Panels: Decke, Böden
und die Ähnlichkeitsreferenz. Jede Datei liegt als FASTA, die meisten
zusätzlich als CSV — geschrieben von `extern.uniprot.schreibe()`, das beide
Fassungen nebeneinanderlegt. Die CSV ist jeweils die **Fassung von Record**,
weil sie die Herkunfts- und Flagspalten trägt; die FASTA ist für Fremdtools da.

Woher die externen Rohdaten kommen (Version, Abrufdatum, SHA256, Lizenz),
steht nicht hier, sondern in `data_tracked/extern/QUELLEN.md`. Diese Datei
beantwortet nur: **welcher Code hat welche Datei aus welchem Eingang gebaut.**

---

## Übersicht

| Datei | n | erzeugt von | Eingang |
|---|---|---|---|
| `real_amps_train.fasta` | 15 507 | `panel.schreibe_split_fasta("train", ...)` über Skript 14, Abschnitt 3 | `data_tracked/split_t075.csv` + `data/all19K_unclustered.faa` |
| `real_amps_test_torres.fasta` | 1 938 | `panel.schreibe_split_fasta("test", ...)` über Skript 14, Abschnitt 3 | dieselben |
| `real_amps_test.fasta` / `.csv` | 24 417 | `extern.referenz.baue_real_amps_test(ausschluss=("train","val"))`, Skript 14, Abschnitt 4 | Torres-Testsplit + `extern/amps_bekannt.csv` |
| `real_amps_test_shuffle.fasta` / `.csv` | 19 672 | `scripts/16_build_shuffle_boden.py` | `real_amps_test.csv`, nur `kanonisch == True` |
| `uniprot_lower.fasta` / `.csv` | 9 999 | `extern.uniprot.baue_uniprot_boden(n=10000)`, Skript 14, Abschnitt 5 | UniProt-FASTA aus `data/cache/DBs/uniprot/` |
| `random_len.fasta` / `.csv` | 10 000 | `extern.zufall.baue_random_len(n=10000)`, Skript 14, Abschnitt 6 | Längenpool aus `real_amps_test.csv` |
| `uniprot_protein.fasta` | 10 000 | `nb/shuffle_scorer.ipynb` | volle Proteine aus dem UniProt-Auszug |
| `uniprot_shuffle_eval.fasta` | 120 | `nb/shuffle_scorer.ipynb` | Teilmenge daraus |

Rollen im Panel: `real_amps_test` ist die **Decke**, `real_amps_test_shuffle`,
`uniprot_lower` und `random_len` sind die **Böden**, `real_amps_train` ist die
Referenz für `max_ident_train` (nicht selbst ein bewertetes Set).

---

## Die Bodenleiter

Drei Böden, jeder entwertet eine andere billige Erklärung für ein gutes
Ergebnis:

| Boden | hält konstant | Frage |
|---|---|---|
| `random_len` | nur die Längenverteilung | Hat das Modell überhaupt etwas gelernt? |
| `real_amps_test_shuffle` | Komposition, Länge, Ladung, Hydrophobizität — exakt | Lesen die Vote-Tools die Reihenfolge, oder nur die Komposition? |
| `uniprot_lower` | echtes Protein, Länge | Ist das Panel spezifisch, oder sagt es zu jedem Peptid ja? |

Der permutierte Boden ist der strengste von den drei, weil er nichts
statistisch adjustiert, sondern konstruktiv konstant hält.

---

## Einzelheiten und Fallstricke

### `real_amps_train.fasta` und `real_amps_test_torres.fasta`

Beide gehen über die `id`-Spalte aus `split_t075.csv`, **nicht** über
Positionen: `data_tracked/torres_train.fasta` hat 19 670 Sequenzen, der Split
nur 19 384 — beim Clustern sind 286 weggefallen.

`real_amps_test_torres` ist der reine Torres-Testsplit und heißt bewusst
anders als `real_amps_test`: Letzteres ist die **erweiterte** Decke aus
Abschnitt 4. Der reine Split bleibt erhalten, damit der Vergleich "gleiche
Verteilung wie train" möglich bleibt.

### `real_amps_test.csv` — die Decke

Torres-Testsplit plus `amps_bekannt` ohne `train` und `val`. `val` fliegt mit
heraus: es hat nie Gradienten erzeugt, aber über den Validation-Loss die
Modellauswahl mitbestimmt.

**24 417 Zeilen, davon 19 672 mit `kanonisch == True`.** Das Panel bewertet
nur die markierten Zeilen — die anderen 4 745 enthalten nicht-proteinogene
Zeichen, und `SequenceSet.__post_init__` lehnt sie beim Bauen ab. Die Datei
bleibt absichtlich vollständig, damit die Zahl der Ausgeschlossenen
berichtbar bleibt statt still zu verschwinden. Wer diese CSV benutzt, muss
den Filter also selbst setzen.

### `real_amps_test_shuffle` — der permutierte Boden

Eine Permutation je kanonischer Deckensequenz, Seed `Config().seed` = 666.
Kein Deduplizieren: jede Zeile ist über die Spalte `original_id` die gepaarte
Kontrolle ihrer Deckenzeile, und Deduplizieren würde die Paarung zerreißen.

Die Spalte `identisch_mit_original` markiert Zeilen, bei denen die Permutation
die Originalsequenz zurückgegeben hat. Bei Länge 1 ist das zwangsläufig so,
bei niedrigkomplexen Sequenzen häufig. Diese Zeilen sind kein Boden, sondern
Decke — die Zahl gehört ins Lauf-Manifest.

Nebennutzen: dieser Boden ist der **Nullpunkt für `logR_shuffle`**. Eine
Permutation einer Permutation ist mit ihrer Vorlage austauschbar, der
Erwartungswert von ΔL ist dort also exakt null. Kommt im Lauf nicht ungefähr
null heraus, ist der ShuffleScorer kaputt und nicht die Generate sind es.

### `uniprot_lower`

Ein Fragment je Protein aus **zytoplasmatischen** Nicht-AMP-Proteinen,
cysteinfrei, kanonisch, Länge 5–50, Rand 25 Reste je Ende, fester Seed.
Zytoplasmatisch und nicht bloß "ohne AMP-Keyword", weil sekretierte Proteine
membranexponiert und häufig kationisch sind — dort stecken die AMP-artigen
Abschnitte.

9 999 statt 10 000 Einträge: eine Dublette ist beim Deduplizieren gefallen.

`baue_uniprot_boden` hängt `max_ident_bekannt` als Spalte an und **verwirft
nichts** — wo der Schnitt liegt, entscheidet man nach der Verteilung, nicht
vorher.

### `random_len`

Aminosäuren unabhängig gezogen, Längen aus derselben Quelle wie beim
UniProt-Boden, damit sich die beiden nur im Inhalt unterscheiden.

Gezogen wird mit `komposition="uniform"`, also gleichverteilt über
`cfg.AS_alphabet`. Das ist der **schwächere** Gegner: echte Proteine sind weit
von Gleichverteilung entfernt, AMPs zusätzlich K/R/L-reich. Ein Modell schlägt
Gleichverteilung also schon, wenn es nur die Komposition gelernt hat.
`baue_random_len` kann stattdessen nach den Häufigkeiten einer Protein-FASTA
ziehen (Parameter `komposition=<pfad>`) — das ist bisher nicht genutzt.

### `uniprot_protein.fasta` und `uniprot_shuffle_eval.fasta`

Volle Proteine, keine Peptidfragmente — 10 000 beziehungsweise 120 Einträge,
Länge rund 150 bis 2 000 Reste. Beide gebaut in `nb/shuffle_scorer.ipynb` aus
demselben UniProt-Auszug, aus dem auch `uniprot_lower` stammt (Download unter
`data/cache/DBs/uniprot/`, Query und Hash in
`data_tracked/extern/QUELLEN.md`). Kein Skript referenziert sie.

Unterschied zu `uniprot_lower`: dort wird **ein Fragment je Protein**
herausgeschnitten (Länge 5–50, cysteinfrei), hier bleiben die Proteine
**vollständig**. Das ist der Zweck — für den Shuffle-Score braucht man
Sequenzen, bei denen die Reihenfolge nachweislich Information trägt, und ein
volles Protein ist der eindeutigste Fall. Die 120 sind die Auswertungsmenge,
die 10 000 der Pool, aus dem sie gezogen wurde.

Damit ergibt sich eine **Dreipunkt-Kalibrierung für `logR_shuffle`**: volle
Proteine deutlich über null, echte AMPs darüber aber kleiner (kompositionell
extrem), der permutierte Boden exakt bei null. Hält diese Ordnung im Lauf
nicht, ist der Scorer kaputt und nicht die Generate sind es.

---

## Was passieren muss, wenn hier etwas neu gebaut wird

- **`report.py`** kennt die Setnamen als Modulkonstanten (`DECKE`, `BOEDEN`).
  Eine neue oder umbenannte Menge muss dort eingetragen werden, sonst bricht
  `build_report` mit "Pflicht-Baselines fehlen" ab. Das ist Davids Datei.
- **Die IDs entstehen in `01_build_fasta.py`** und nur dort. Ändert sich der
  Längenfilter, verschiebt sich die Zuordnung `id -> sequence`, und
  `split_t075.csv` sowie alles hier wird unbrauchbar.
- **Der Score-Cache** liegt unter `cache/scores/<fingerprint>.parquet` und ist
  auf die **Sequenz** gekeyt, nicht auf das Set. Eine neu gebaute Menge mit
  denselben Sequenzen kostet also nichts.
