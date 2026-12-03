# Quellen der externen AMP-Datenbanken

Diese Datei dokumentiert, **was genau** aus den externen Quellen geholt wurde und
**wann**. Grund: die Datenbanken werden laufend aktualisiert. Ohne Version und
Abrufdatum ist später nicht mehr feststellbar, auf welchem Stand eine Auswertung
beruht — und genau das fragt ein Gutachter.

Die Rohdateien liegen **unverändert** unter `data/cache/DBs/<db>/` (untracked).
Nicht umbenennen, nicht in Excel öffnen und neu speichern: eine von Excel neu
geschriebene xlsx ist nicht mehr dieselbe Datei, und Excel macht aus Sequenzen
gelegentlich Datumsangaben.

Die daraus erzeugten normalisierten CSVs liegen in `data_tracked/extern/`.
Ob sie in ein **oeffentliches** Repo mitgehen duerfen, ist pro Datenbank
unterschiedlich — siehe Abschnitt D in
`notizen/veroeffentlichung_checkliste.md`. Im jetzigen Arbeitsrepo gehen sie
mit ins Git.

Hash berechnen (macOS):

```bash
shasum -a 256 data/cache/DBs/<db>/<datei>
```

Zeilen zählen:

```bash
wc -l data/cache/DBs/<db>/<datei>
```

---

## DBAASP

Zugang ueber die REST-API, kein Dateidownload.

- Endpunkt: `https://dbaasp.org/peptides?limit=&offset=`
- Abrufdatum: 2026-11-24
- `totalCount` zum Abrufzeitpunkt: 25 542
- Seitengroesse (`limit`): 200
- Anzahl geholter Seiten: 128
- Detailabrufe nach Spezies- und Kandidatenfilter: 4 560 (von 25 542)
- Eindeutige Peptid-IDs im Cache: 4 560
- Cache: `data/cache/DBs/dbaasp/liste/`, `.../liste_<spezies>/`, `.../detail/`
- Erzeugte CSV: `data_tracked/extern/dbaasp_messungen.csv`, 40 725 Zeilen,
  4 195 Peptid-IDs, 3 799 eindeutige Sequenzen
- Version laut Website: keine laufende Nummer angegeben; Publikationsstand ist
  DBAASP v3 (Pirtskhalava et al. 2021, NAR 49, D288-D297)
- Lizenz: widerspruechlich. "Data access policy" nennt die Daten public domain
  und frei verteilbar, die Klausel "Non-Distribution of Data" verbietet jede
  Weitergabe. Siehe Abschnitt D der Veroeffentlichungs-Checkliste.
- Bemerkungen: Detailabruf pro Peptid noetig, die Aktivitaetsmessungen stehen
  nicht in der Listenantwort. Das Feld `activity` ist **immer** ug/ml und
  kollabiert die Zensierung: ">200" erscheint als `200.0`. Deshalb wird die
  Zensur aus dem Rohfeld `concentration` geparst und nur die Zahl aus
  `activity` genommen. Molmasse fuer 87,6 % der Zeilen (Rest ohne
  bestimmbares MW).

## DRAMP

- Version laut Website: **DRAMP 5.0** (Seite zuletzt aktualisiert 2026-10-20)
- Downloadseite: https://dramp.cpu-bioinfor.org/downloads/
  (dort unter den General-Datensaetzen; kein stabiler Direktlink hinterlegt,
  der Download laeuft ueber die Seite)
- Abrufdatum: 2026-11-24
- Datei: `data/cache/DBs/dramp/general_amps.xlsx`
- Eintraege: 12 784 Zeilen, 28 Spalten
- SHA256: `1f376e89596a01e0a186258ada2d2c29bcde2e520abfe2969a618b824958f25e`
- Erzeugte CSVs:
  - `data_tracked/extern/dramp_novelty.csv`, 11 485 eindeutige Sequenzen
  - `data_tracked/extern/dramp_vergleich.csv`, 2 808 Messungen ueber
    843 eindeutige Sequenzen (857 Peptid-IDs)
- Lizenz: CC BY 4.0 fuer die general- und clinical-Daten. Zu zitieren:
  Ma T. et al. (2026) DRAMP 5.0 ..., Nucleic Acids Research, gkag989.
  Fuer die Patent-AMPs verlangt die Seite eine Autorisierung. Sie wurden
  **nachtraeglich dazugenommen**, weil sie einen grossen Teil des
  DRAMP-Bestands ausmachen -- siehe den eigenen Abschnitt "DRAMP Patent"
  unten. Vor einer Veroeffentlichung muss geklaert sein, ob die
  Autorisierung vorliegt: Abschnitt D in
  `notizen/veroeffentlichung_checkliste.md`.
- Bemerkungen: nur das General-Subset. `Antibacterial.xlsx` ist eine Teilmenge
  davon und wurde nicht geladen. Die MIC-Angaben stehen als Freitext im Feld
  `target_organism`, mit gemischten Einheiten und Schreibweisen des
  My-Zeichens; der Parser verwirft, was er nicht eindeutig lesen kann.

## DRAMP Patent

Derselbe Download-Weg wie DRAMP general, aber eine eigene Datei und ein
eigener Abschnitt, weil die Lizenzlage abweicht.

- Version laut Website: **DRAMP 5.0** (dieselbe Seite wie general)
- Downloadseite: https://dramp.cpu-bioinfor.org/downloads/
- Abrufdatum: 2026-11-25
- Datei: `data/cache/DBs/dramp/patent_amps.xlsx`
- Eintraege: 18 715 Zeilen, 13 Spalten
- SHA256: `1e4a37c31abba5d54c4c36b55c6674a086e31c5c6d4530055cb5974cd34dcd90`
- Erzeugte CSV: `data_tracked/extern/dramp_patent_novelty.csv`, 16 586 Zeilen,
  16 586 eindeutige Sequenzen (Spalten `dramp_id, sequence, sequence_length,
  name, source`)
- Erzeugt von: `extern.dramp.baue_novelty_csv(df=lade_patent(), out_pfad=...)`
  -- derselbe Parser wie fuer general, der Patentsatz hat dieselben
  Spaltennamen
- Lizenz: **Autorisierung verlangt**, keine CC-BY-Freigabe wie bei general.
  Im Arbeitsrepo enthalten; vor einer Veroeffentlichung zu klaeren, siehe
  Abschnitt D in `notizen/veroeffentlichung_checkliste.md`.
- Warum trotzdem dabei: ohne den Patentsatz deckt die Novelty-Referenz nur
  53,3 % von Torres' Trainingssequenzen ab, mit ihm 99,6 %. `amps_bekannt`
  hat mit Patenten 41 791 Sequenzen, ohne sie 26 853. Mit der kleineren
  Referenz waere die gemessene Neuheit unserer Generate systematisch
  ueberschaetzt -- Sequenzen gaelten als neu, nur weil die Vergleichsmenge
  sie nicht kennt.
- Nur als Novelty-Referenz verwendet, nicht fuer den Praediktorenvergleich:
  der Patentsatz traegt keine brauchbaren MIC-Angaben.

## dbAMP

**Nicht verwendet.** Fallengelassen, weil DBAASP und DRAMP den synthetischen
Bestand bereits abdecken und der Mehrertrag den Parsing-Aufwand nicht
rechtfertigt. Der leere Ordner `data/cache/DBs/dbamp/` kann weg.

## APD

- Version laut Website: **APD6**, Stand 2026-01-01 (6 309 Peptide gesamt:
  3 379 natuerlich, 2 290 synthetisch, 373 vorhergesagt)
- Seite: https://aps.unmc.edu/downloads
- Direkter Dateilink:
  https://aps.unmc.edu/assets/sequences/naturalAMPs_APD2024a.fasta
- Abrufdatum: 2026-11-24
- Datei: `data/cache/DBs/apd/naturalAMPs_APD2024a.fasta`
- Eintraege: 3 306 Peptide in 3 307 FASTA-Headern, siehe Bemerkung unten
- SHA256: `b2d30bbbe57a383220d5fa68fda5a73728d2345f88585a78aa5f9e9546cd3d66`
- Erzeugte CSV: `data_tracked/extern/apd_novelty.csv`, 3 306 Zeilen,
  Spalten `apd_id, sequence, sequence_length`
- Lizenz: keine eingeraeumt. Seitenfuss "All Rights Reserved". Um Zitation
  wird gebeten: Wang G., Schmidt C., Li X., Wang Z. (2026) APD6 ...,
  Nucleic Acids Research 54, D363-D374.
- Bemerkungen: keine quantitativen MICs, deshalb nur Novelty-Referenz. Nur das
  Natural-Subset; synthetische und vorhergesagte AMPs gibt es nicht als Datei.
  Keine nicht-kanonischen Zeichen, keine doppelten Sequenzen. Laenge Median 29,
  min 2, max 183; sechs Eintraege liegen unter 5 Resten und bleiben drin, sie
  erzeugen bei `-c 0.8` ohnehin keine Treffer.

**Pseudo-Header in der Quelldatei.** Die Datei beginnt mit der Zeile
`>Your search led to 3306 peptides`. Das passiert nicht beim Herunterladen,
sondern steckt so in der Datei auf dem Server: APD erzeugt die FASTA offenbar
ueber dieselbe Suchfunktion wie die Weboberflaeche, und deren Trefferzeile wird
als erster Header mitgeschrieben. Daher 3 307 Header fuer 3 306 Peptide.
`extern/apd.py` filtert auf das Kennungsmuster `AP\d{4,6}` und meldet, wie
viele Header verworfen wurden -- erwartet ist genau 1. Wird daraus mehr, hat
sich das Format der Quelle geaendert.

**Zur Datei im Cache.** Gespeichert ueber den Browser, der die Endung ".txt"
anhaengt; die Endung wurde entfernt, damit der Name dem auf dem Server
entspricht. Der Inhalt blieb unangetastet, reine LF-Zeilenenden, keine
CRLF-Wandlung. Eine frueher von Hand aus der Browseransicht kopierte Fassung
(`natualAMPs_APD2024a.fasta`, ohne "r") war inhaltlich identisch -- gleiche
3 307 Header, gleiche 3 306 eindeutigen Sequenzen, gleiche Laengenstatistik --
und unterschied sich nur im fehlenden Zeilenumbruch am Dateiende. Sie ist
ersetzt; der Hash oben gehoert zum Download.

---

## UniProt (Negativquelle, kein AMP-Datensatz)

Keine AMP-Datenbank, sondern die Quelle fuer den Spezifitaets-Boden: Fragmente
aus Proteinen, die sicher keine AMPs sind.

- Seite: https://www.uniprot.org
- Query (Suchfeld, woertlich):

  ```
  (reviewed:true) AND (cc_scl_term:SL-0086) AND (length:[150 TO 2000])
  NOT (cc_scl_term:SL-0243)
  NOT (keyword:antimicrobial) NOT (keyword:antibiotic) NOT (keyword:fungicide)
  ```

  SL-0086 ist Cytoplasm, SL-0243 ist Secreted. Zytoplasmatisch statt nur
  "ohne AMP-Keyword", weil sekretierte Proteine membranexponiert und haeufig
  kationisch sind -- dort stecken die AMP-artigen Abschnitte.
- Abrufdatum: 2026-11-25
- Trefferzahl laut UniProt: 149 816
- Datei: `data/cache/DBs/uniprot/uniprotkb_reviewed_true_AND_cc_scl_term_2026_11_25.fasta.gz`
  (FASTA canonical, gepackt belassen wie vom Server geliefert;
  `extern.apd.lese_fasta` liest .gz direkt)
- Eintraege in der Datei: 149 816 -- stimmt mit der Trefferzahl ueberein, der
  Download ist also vollstaendig
- SHA256: `8cdbeb006b728c3be62ee29d0517c06d1f39b79c71e25b34bb4ad260ea9bf4b7`
- Proteinlaenge: Median 353, min 150, max 2000
- Erzeugte Datei: `splits/uniprot_lower.fasta` (+ .csv), ein Fragment je
  Protein, cysteinfrei, kanonisch, Laenge 5-50, Rand 25 je Ende, fester Seed
- Lizenz: CC BY 4.0 (UniProt-Konsortium). Weiterverbreitung mit
  Namensnennung erlaubt.
- Bemerkungen: die Proteine werden vom Modul zufaellig mit festem Seed
  gezogen, nicht in Dateireihenfolge -- UniProt liefert nach Accession, und
  die korreliert mit Organismus und Einreichungsjahrzehnt.

---

## Zusammengeführter Datensatz: `amps_bekannt`

Die Novelty-Referenz. Speist `max_ident_bekannt` im Panel, also die Aussage
"aehnelt irgendeinem bekannten AMP".

- Erzeugt am: 2026-11-26 (CSV), 2026-11-25 (FASTA)
- Erzeugt von: `extern.referenz.baue_novelty_referenz(mit_patent=True)`,
  aufgerufen in `scripts/14_eval_external_data.py`, Abschnitt 2
- Eingaenge, jeweils nach eigener Deduplizierung:

  | Quelle | eindeutige Sequenzen | woher |
  |---|---|---|
  | DBAASP | 20 178 | `_aus_dbaasp()` -- der **Listencache** mit allen Sequenzen, nicht der Detailcache (der hat nur die Zielspezies) |
  | DRAMP general | 11 485 | `dramp_novelty.csv` |
  | DRAMP patent | 16 586 | `dramp_patent_novelty.csv` |
  | APD | 3 306 | `apd_novelty.csv` |

- Dedupliziert nach: **`sequence` allein**, nach `strip()` und `upper()`.
  Kein zusammengesetzter Schluessel -- fuer eine Novelty-Referenz zaehlt nur,
  ob die Sequenz irgendwo bekannt ist, nicht unter welchen Messbedingungen.
- Eindeutige Sequenzen nach Deduplizierung: **41 791**
- Ausgabe: `data_tracked/extern/amps_bekannt.csv` und `.fasta`
  (Spalten `id, sequence, quellen, n_quellen, sequence_length`; `quellen` ist
  alphabetisch mit "|" verbunden, z.B. `apd|dbaasp|dramp`)
- Laenge: Median 17, min 1, max 190
- Ueberschneidung der Quellen: 34 091 der 41 791 Sequenzen stehen in **genau
  einer** Quelle. Die vier Datenbanken sind also weit weniger redundant, als
  man erwartet -- jede einzelne weglassen heisst, echte Abdeckung verlieren.

  Am deutlichsten beim Patentsatz: **14 938 seiner 16 586 Sequenzen (90,1 %)
  stehen in keiner der anderen drei Quellen.** Das ist der Grund, ihn trotz
  der Lizenzlage mitzunehmen -- ohne ihn deckt die Referenz nur 53,3 % von
  Torres' Trainingssequenzen ab statt 99,6 %, und die gemessene Neuheit
  unserer Generate waere systematisch ueberschaetzt.

- Bemerkungen: keine Einheitenumrechnung und keine zensierten Werte, weil
  hier nur Sequenzen zusammengefuehrt werden und keine Messwerte. Der
  Praediktorenvergleich benutzt eine andere Menge
  (`eval_sets/tool_val.csv`), dort stehen die MIC-Fragen.
- Das Gegenstueck ohne Patente erzeugt man mit `mit_patent=False` **und einer
  eigenen `out_csv`** -- sonst wird die gute Referenz ueberschrieben. Ohne
  Patente sind es 26 853 Sequenzen.
