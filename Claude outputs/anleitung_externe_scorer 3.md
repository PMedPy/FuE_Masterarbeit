# Externe Scorer: AntiBP3 und HemoPI — Einrichtung und Merge

Für David · Stand 2026-12-01 · Paul

---

## 1. Was neu im Repo ist

| Datei | Ort | Zweck |
|---|---|---|
| `environment-amp-antibp3.yml` | Repo-Wurzel | Env für AntiBP3 |
| `environment-amp-hemopi.yml` | Repo-Wurzel | Env für HemoPI2 |
| `README.md` | Repo-Wurzel | u.a. AntiBP3-Doku mit Limitierungen |
| `Claude outputs/panel_external_scorer.py` | — | **Code zum Mergen** in `src/aguirre/panel/external.py` |
| `Claude outputs/hemopi_scorer_kurz.md` | — | Kurzübersicht HemoPI |

Beide YAML liegen **flach neben `environment.yml`**, nicht in `wrath_of_god/`.

---

## 2. Environments anlegen

Einmal pro Maschine. Auf dem Cluster auf dem **Login-Knoten** — der Rechenknoten hat kein Netz (`HF_HUB_OFFLINE=1` im Slurm-Skript).

```bash
cd ~/FuE_Masterarbeit        # Pfad anpassen
conda env create -f environment-amp-antibp3.yml
conda env create -f environment-amp-hemopi.yml
```

Sofort prüfen:

```bash
conda run -n amp-antibp3 python -c "import sklearn; print(sklearn.__version__)"   # 1.2.2
conda run -n amp-antibp3 antibp3 -h | head -3
conda run -n amp-hemopi  python -c "import sklearn; print(sklearn.__version__)"   # 1.3.1
conda run -n amp-hemopi  hemopi2_classification -h | head -3
```

**`fue-amp` bleibt unberührt.** Niemals `antibp3`, `hemopi2` oder `scikit-learn=1.2.2` dort installieren — der sklearn-Pin zieht `numpy<2` nach und beschneidet die Umgebung, in der PyTorch, transformers und ProGen2 laufen. Aufruf immer per Subprozess über `conda run -n <env>`, nie per `import`. Gleiches Prinzip wie bei `mmseqs2` und APEX.

Platz: AntiBP3 ca. 250 MB, HemoPI ca. 1–2 GB (torch).

### Warum die Pins so sind

- **AntiBP3** deklariert `scikit-learn` **gar nicht**, braucht es aber. Erforderlich ist genau `1.2.2`: ab sklearn 1.3 erwartet der Baum-Entpacker das Knotenfeld `missing_go_to_left`, das in den mitgelieferten Pickles fehlt. Geprüft und gescheitert: 1.6.1, 1.5.2, 1.3.2. Daraus folgen `numpy<2`, `pandas<3`, python 3.11.
- **HemoPI2** deklariert `pytorch` **nicht**, braucht es aber bei jedem Aufruf — auch bei `-m 1` —, weil Tokenizer und ESM-Modell auf Modulebene geladen werden. `scikit-learn==1.3.1` pinnt das Paket selbst.

---

## 3. Merge in `src/aguirre/panel/external.py`

`panel_external_scorer.py` enthält:

- `SubprocessScorer` — **vollständig implementiert** (war Stub)
- `AntiBP3Kopf` — neu, intern
- `AntiBP3Scorer` — implementiert
- `HemoPIScorer` — implementiert

**Nicht** enthalten, bleibt bei dir: `MacrelScorer`, `AMPlifyScorer`, `DummyVoteScorer`.

> **Konfliktpunkt.** `SubprocessScorer` ist die gemeinsame Basisklasse, die du für Macrel und AMPlify ebenfalls brauchst. Hast du sie unabhängig implementiert, gibt es zwei Fassungen — es darf nur eine geben. Die hier ist gegen zwei echte Tools getestet und enthält die Prüfungen, die sich dabei als nötig erwiesen haben. Vor dem Mergen kurz abstimmen.

### Was `SubprocessScorer` dir abnimmt

`score()` ist fertig und wird nicht überschrieben: Gate, Deduplizieren, Chunking, FASTA schreiben, Aufruf, Parsen, Rückmappen auf die Eingabereihenfolge, NaN-Zeilen, vier Prüfungen, Aufräumen. Für ein neues Tool bleiben:

```python
class XScorer(SubprocessScorer):
    name = "x"
    columns = ["p_x"]
    env = "amp-x"
    min_len = ...        # None = keine Grenze
    max_len = ...
    def tool_version(self) -> str: ...
    def build_command(self, fasta: Path, out: Path) -> list[str]: ...
    def parse_output(self, out: Path) -> pd.DataFrame: ...
```

`build_command` läuft mit `cwd` = Arbeitsverzeichnis, es genügen Dateinamen. `parse_output` gibt `["sequence"] + columns` zurück, joinbar über die Sequenz.

### Was nichts braucht

- **`panel/__init__.py`**: unverändert. Es importiert `SubprocessScorer`, `AntiBP3Scorer` und `HemoPIScorer` schon; `AntiBP3Kopf` ist intern und wird nicht exportiert.
- **`scripts/13_eval_panel.py`**: unverändert. Es instanziiert `AntiBP3Scorer()` und `HemoPIScorer()` bereits und setzt `cfg.scorer_auswahl` aus `sc.name` — kein Config-Eintrag nötig.
- **`pyproject.toml`**: unverändert. Keine neue Laufzeit-Abhängigkeit, der Aufruf geht über Subprozess.
- **`evaluation.py`**: unverändert, bleibt eingefroren.

### Zwei offene TODOs (bewusst nicht gemacht)

1. `tool_version()` steht zweimal fast gleich da. Ließe sich mit einem Klassenattribut `pip_paket` in `SubprocessScorer` zusammenfassen. Nicht gemacht, weil es getesteten Code ändert.
2. Env-Namen stehen als Klassenattribute, nicht in `Config`. Vorschlag:
   ```python
   tool_envs: dict[str, str] = field(default_factory=lambda: {
       "macrel": "amp-macrel", "amplify": "amp-amplify",
       "antibp3": "amp-antibp3", "hemopi": "amp-hemopi"})
   ```

---

## 4. Änderungen am Spaltenschema (Spec Abschnitt 7)

Abschnitt 7 ist das verbindliche Schema — hier die Abweichungen, damit die Spalten-Konkatenation beim Zusammenführen der beiden Eval-Hälften funktioniert:

| Spalte | Status | Inhalt |
|---|---|---|
| `p_antibp3` | wie Spec | Stimme = **GV-Kopf** (Spec sagte nicht, welcher) |
| `p_antibp3__gp` | **neu** | Wahrscheinlichkeit gram-positiv |
| `p_antibp3__gn` | **neu** | Wahrscheinlichkeit gram-negativ |
| `p_antibp3__gv` | **neu** | Wahrscheinlichkeit gram-variabel (= `p_antibp3`) |
| `gram_antibp3` | wie Spec | `pos`/`neg`/`var`, **argmax** über die drei Köpfe |
| `flag_antibp3_overlap` | **neu** | `boolean`, True bei Länge < 16 |
| `p_hemo_hemopi` | wie Spec | HemoPI2 `-m 1`, Wahrscheinlichkeit 0–1 |

Warum die drei Einzelwahrscheinlichkeiten: damit die Gram-Regel später ohne Neuberechnung änderbar ist (als `GramRule(Aggregator)`, analog zu `VoteRule`). Eine Spalte **nachträglich hinzuzufügen** zwingt zum Löschen des Caches und 150 000 neuen Tool-Aufrufen; eine wegzunehmen ist kostenlos.

`is_amp` entsteht **nie** in einem Scorer, immer in `VoteRule`.

---

## 5. Gates und Coverage — gehört nach T1

| Tool | Gate | aguirre-small_50k | real_amps_test |
|---|---|---|---|
| AntiBP3 | L 8–50, kein BJOUXZ | 97,4 % | 76,5 % |
| HemoPI2 | L 3–40, kein BJOUXZ | 91,9 % | 83,1 % |
| Schnittmenge | L 8–40 | 89,3 % | 74,6 % |

Keiner der Gates ist Teilmenge des anderen. Das effektive n des Panels ist die Schnittmenge aller Vote-Tools, nicht die Setgröße — und die ausgeschlossenen Sequenzen sind nicht zufällig, sondern die kürzesten und längsten. `gate_gruende(sequences)` liefert die Aufschlüsselung (`zu_kurz` / `zu_lang` / `nicht_kanonisch`) direkt für T1.

---

## 6. Zwei Eigenschaften, die beide Tools teilen

1. **Sie scheitern mit Exitcode 0** und schreiben dabei keine Ausgabedatei. Ein `returncode`-Test erkennt das nicht. Geprüft wird, ob die Datei existiert und ob jede übergebene Sequenz zurückgekommen ist.
2. **Eine einzige zu kurze Sequenz vernichtet den ganzen Aufruf** — AntiBP3 per `sys.exit()` unter 8 Resten, HemoPI2 per Division durch Null unter 3 Resten. Das Gate greift deshalb **vor** dem Schreiben der FASTA.

Beide kürzen außerdem zu lange Sequenzen stillschweigend (AntiBP3 über 50, HemoPI2 über 40) und legen Hilfsdateien mit festen Namen ab — daher ein eigenes Arbeitsverzeichnis je Aufruf, unter `TMP_DIR`, das nur bei Erfolg gelöscht wird.

---

## 7. Slurm: Vorabprüfung

`cfg.fingerprint` ruft `tool_version()` und damit `conda run`. Fehlt ein Env, stirbt Skript 13 erst beim Schreiben des Manifests — nach dem Laden aller Modelle. Besser früh scheitern, analog zur bestehenden `mmseqs`-Prüfung:

```bash
for e in amp-antibp3 amp-hemopi; do
    conda run -n "$e" python -c "import sklearn" >/dev/null 2>&1 \
        || { echo "FEHLER: conda-Env $e fehlt oder ist defekt"; exit 1; }
done
```

Das `source "$(conda info --base)/etc/profile.d/conda.sh"` steht in den Eval-Skripten schon — `conda run` funktioniert im Batch-Job damit ohne Zusatzarbeit.

---

## 8. Stand und was als Nächstes kommt

Nach Abschnitt 6 der Spec:

- [x] `SubprocessScorer` + ein Tool, gegen echte Sequenzen getestet
- [ ] Macrel, AMPlify *(David)*
- [x] AntiBP3
- [x] HemoPI
- [ ] `VoteRule` + `AgreementMatrix`, zuerst gegen `DummyVoteScorer`
- [ ] `ShuffleScorer` über ProGen2
- [ ] ANIA als Batch + `AniaScorer`
- [ ] `report.py`

Offen zur Abstimmung: Schwelle des Sicherheits-Votes (derzeit 0,46, die Tool-Vorgabe für HemoPI2-RF — beim AMP-Vote haben wir auf einheitliche 0,5 gezwungen, hier gibt es keinen Vergleichszwang, weil Macrel Hämolyse als ja/nein liefert).
