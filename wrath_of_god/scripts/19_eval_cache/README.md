# 19 — Score-Cache für den Eval-Lauf warmrechnen

Diese Jobs rechnen **keinen Report**. Sie füllen nur den Evaluator-Cache.

| Datei | was |
|---|---|
| `19_fill_cache.py` | das Skript. Pool bauen, Scorer laufen lassen, Cache füllen |
| `cache_cpu.slurm` | Job-Array, 4 Tasks: Macrel, AMPlify, AntiBP3, HemoPI2 — ohne GPU |
| `cache_gpu.slurm` | ein Job, **eine** GPU: APEX, ProGen2, ESM-PPPL, Entropie, ident_bekannt |
| `cache_cpu_nachlauf.slurm` | Nachlauf für Macrel und AMPlify, mit 8 Kernen (siehe unten) |
| `cache_shuffle.slurm` | Shuffle-Score über den Pool, eine GPU, ~14 h |
| `cache_macrel_roh.slurm` | Lauf A: Macrel samt Initiator-Methionin, ~15 min |

## Warum der Schnitt?

Der Cache ist **allein über die Sequenz** geschlüsselt, eine Datei je
`scorer.fingerprint`. Daraus folgt dreierlei:

Das Warmrechnen braucht **keine Set-Namen und kein Spaltenschema** — nur
die Vereinigungsmenge aller Sequenzen. Es ist damit vom offenen
Set-Renaming.

Eine Sequenz, die in mehreren Sätzen steht, wird **einmal** gerechnet.
Über die sieben Sätze sind das 209 343 kanonische Sequenzen, dedupliziert
207 740.

**Verschiedene** Scorer dürfen parallel laufen, **derselbe** Scorer nicht:
zwei Prozesse auf einer Cache-Datei verlieren Schreibvorgänge. Deshalb ein
Array-Task je Werkzeug — und deshalb darf `cache_cpu.slurm` nicht auf
Teilmengen desselben Werkzeugs umgebaut werden.

## Reihenfolge

```bash
cd ~/FuE_Masterarbeit && mkdir -p slurm_logs

# 1. Nachsehen, was schon im Cache liegt. Lädt kein Modell, dauert Sekunden.
#    Geht ausnahmsweise auf dem Login-Knoten.
python wrath_of_god/scripts/19_eval_cache/19_fill_cache.py --bestand

# 2. Beide Jobs, gleichzeitig.
sbatch wrath_of_god/scripts/19_eval_cache/cache_cpu.slurm
sbatch wrath_of_god/scripts/19_eval_cache/cache_gpu.slurm

squeue -u $USER
tail -F slurm_logs/fue-cpu_*_1.out      # Array: %A_%a, hier Task 1 = amplify
```


## Was im ersten Durchgang schiefging (Jobs 6838/6839, 04.12.)

Der GPU-Job lief komplett durch. Vom CPU-Array wurden AntiBP3 und HemoPI2
fertig, die anderen zwei nicht:

**Macrel** stürzte nach 10 000 Sequenzen ab. Es entfernt das N-terminale
Methionin, aus der Sequenz `M` wird dabei der leere String, und
`macrel_features.py` greift danach auf dessen letztes Zeichen zu →
`IndexError`, Exitcode 1, ganzer Block tot. Behoben durch `min_len = 2` am
`MacrelScorer`.

**AMPlify** lief ins Zeitlimit, bei 111 984 von 207 740. Die Ursache lag
nicht am Werkzeug, sondern an diesem Verzeichnis: das Array stand auf
2 Kernen, der Benchmark lief mit 8. AMPlify ist TensorFlow und nutzt
Threads — 514 ms je Sequenz statt 142,7. Dazu kommt Faktor 1,33 aus dem
Padding auf die Blockmaximallänge. `cache_cpu.slurm` steht jetzt auf 8.

## Offen

`shuffle_esm2` ist **in keinem der beiden Jobs**. Der Shuffle-Scorer
rechnet je Sequenz `n_perm + 1` Perplexitäten, bei `n_perm = 50` also das
Einundfünfzigfache von `esm2_pppl`. Das ist eine eigene Größenordnung und
braucht erst eine Messung, dann einen eigenen Job.

