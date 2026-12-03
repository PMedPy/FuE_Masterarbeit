# HemoPIScorer — Kurzübersicht

Stand 2026-12-01 · Familie **Sicherheit** · Spalte `p_hemo_hemopi`

## Was nötig war

- Eigenes Env `amp-hemopi` (`environment-amp-hemopi.yml`)
- `pip install hemopi2==1.3` — Modelle sind dabei (223 MB), kein Download
- **`pytorch` von Hand ergänzen** — nicht deklariert, aber `import torch` steht auf Modulebene
- **kein** `perl` — nur für MERCI (`-m 2`/`-m 4`), wir nutzen `-m 1`
- `scikit-learn` nicht pinnen — HemoPI2 verlangt selbst `==1.3.1`

## Logik

- Ein Aufruf, ein Subprozess: `hemopi2_classification -j 1 -m 1 -t 0.46 -d 2`
- Erbt alles von `SubprocessScorer` → nur 3 Methoden + Klassenattribute
- CSV `SeqID, Sequence, ML Score, Prediction` → Join über `Sequence`
- `Prediction` wird verworfen; Ja/Nein fällt zentral, nicht im Scorer
- Gate: **L = 3 bis 40**, sonst NaN-Zeile
- Fingerprint: `hemopi-v1.3-m1` (Modellnummer drin → Modellwechsel = neuer Cache)

## Modellwahl: warum `-m 1`

- `-m 3`/`-m 4` (**Default!**) sitzen auf `facebook/esm2_t6_8M_UR50D`
- Das ist Aguirre **Smalls** Encoder → Small würde von seinem eigenen Encoder bewertet, Big nicht
- Gleiche Asymmetrie, die Spec 4.2 für die ESM-PPPL ausschließt
- `-m 1` = Random Forest auf Komposition → symmetrisch
- Schwächer als bei der PPPL (liest Sequenz, nicht Latents), aber vorhanden

## Tücken

| Tücke | Folge |
|---|---|
| **L ≤ 2 killt den ganzen Aufruf** (Division durch Null, Tripeptid-Komposition) | Gate muss **vor** dem FASTA-Schreiben greifen |
| Scheitert **mit Exitcode 0**, ohne Ausgabedatei | Prüfung hängt am Ergebnis, nicht am returncode |
| `os.system()` intern, Rückgabewerte ignoriert | dito |
| **L > 40 wird stillschweigend gekürzt** | `max_len = 40`, Trunkierungsprüfung in `parse_output` |
| Fügt ID/Sequenz/Score über **Zeilenposition** zusammen | Join über `sequence`, Vollständigkeit prüfen |
| Temp-Dateien mit festen Namen (`out2`, `ctc_output2`, …) | eigenes Arbeitsverzeichnis je Aufruf |
| ESM-Modell lädt auch bei `-m 1` | Startzeit, nicht Ergebnis — große Chunks nutzen |
| stderr enthält harmlose torch-Warnung (macOS) | nicht-leeres stderr ≠ Fehler |
| Gibt bei `-m 3/4` die Spalte `ESM Score` statt `ML Score` | Spaltenprüfung bricht ab → fängt falsches Modell |

**Gut:** `-d` hat Default 2 (alle Peptide), 3 Dezimalstellen, räumt eigene Temps auf, scheitert hart statt still.

## Coverage (gemessen)

| Set | HemoPI 3–40 | AntiBP3 8–50 | Schnittmenge |
|---|---|---|---|
| aguirre-small_50k | 91,9 % | 97,4 % | 89,3 % |
| real_amps_test | 83,1 % | 76,5 % | 74,6 % |

Keiner der Gates ist Teilmenge des anderen: HemoPI nimmt L 3–7, AntiBP3 nimmt L 41–50.

## Beim Berichten nicht vergessen

- Median lag im Test bei **0,425**, Schwelle ist **0,46** → die Rate sitzt mitten in der Verteilungsmasse und ist extrem schwellenempfindlich. **Verteilung berichten (ECDF, P2), nicht nur die Rate.**
- Hämolyse-Rate ohne **train-AMP-Anker** ist bedeutungslos: viele echte AMPs sind hämolytisch (Melittin).
