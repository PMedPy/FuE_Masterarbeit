#!/usr/bin/env python
"""12.2: Aguirre Big gegen Small (821,5 M gegen 18,2 M Parameter).

Nachfolger von 12_eval_3_small_vs_big.py. Zusaetzlich mit Laufmetadaten
und damit die Fassung, die fuer Auswertungen gilt.

Schritte:
1. Config, Pfade, Definitionen
2. Daten in SequenceSets
3. Evaluation
4. Filter
5. Vergleiche
6. Laufmetadaten
"""


# === 0 Importe ===

# Extern:
import json
import os
import platform
import subprocess
from datetime import datetime

# Aus Projekt:
from aguirre.config import Config, PROJECT_ROOT, RESULTS_DIR, RUNS_DIR, CACHE_DIR
from aguirre.evaluation import (
    SequenceSet,
    Evaluator,
    MICFilter,
    SimilarityFilter,
    DiversityFilter,
    baue_scorer,
    kaskade,
    compare,
)


# === 1 Helfer-Funktionen ===

def git_stand(projekt):
    """Commit und ob uneingecheckte Aenderungen drin sind."""
    def g(*a):
        return subprocess.run(["git", "-C", str(projekt), *a],
                              capture_output=True, text=True).stdout.strip()
    commit = g("rev-parse", "--short", "HEAD")
    return {"commit": commit or None,
            "dirty": bool(g("status", "--porcelain")) if commit else None}


# === 2 Evaluation ===

# --- 1 Config anpassen, Pfade + Definitionen ---
laufname = f"eval_3_small_vs_big_{datetime.now():%Y-%m-%d_%H%M}"
RUN_PATH = RUNS_DIR / laufname
RUN_PATH.mkdir(parents= True, exist_ok= False)
cfg = Config()

cfg.esm_scorer_model_name = "esm2_t6_8M_UR50D"
cfg.esm_scorer_embed_dim = 320

SAMPLES_DIR = RESULTS_DIR / "50k_samples"
SMALL_PATH = SAMPLES_DIR / "aguirre-small_50k.faa"
BIG_PATH = SAMPLES_DIR / "ampdiffusion_650M_50k.faa"

scorer = ["aa_entropy", "progen2", "esm2_pppl", "apex", "ident_bekannt"]
filters = [
    MICFilter.from_config(cfg_in= cfg),
    SimilarityFilter.from_config(cfg_in= cfg),
    DiversityFilter.from_config(cfg_in= cfg)
]

cfg.scorer_auswahl = tuple(scorer)
cfg.to_yaml(RUN_PATH / "config.yaml")

# --- 2. Daten in SequenceSets ---
Small_set = SequenceSet.from_fasta(path= SMALL_PATH, name= "Aguirre Small")
Big_set = SequenceSet.from_fasta(path= BIG_PATH, name= "Aguirre Big")

# --- 3. Evaluation mit Evaluatorklasse ---
scorers = baue_scorer(scorer, cfg)
Eval = Evaluator(
    scorers= scorers,
    cache_dir= CACHE_DIR / "scores",
)

Small_set_eval = Eval.run(seqset= Small_set)
Big_set_eval = Eval.run(seqset= Big_set)

# --- 4. Filter ---
Small_set_eval_filtered, small_stufen = kaskade(
    seqset= Small_set_eval, filters= filters)
Big_set_eval_filtered, big_stufen = kaskade(
    seqset= Big_set_eval, filters= filters)

# --- 5. Vergleicher ---
gruppe1 = {"Aguirre Small": Small_set_eval, "Aguirre Big": Big_set_eval}
gruppe2 = {
    "Aguirre Small (gefiltert)": Small_set_eval_filtered,
     "Aguirre Big (gefiltert)": Big_set_eval_filtered}

vergleich_1 = compare(
    groups= gruppe1,
    out_dir= RUN_PATH,
)
vergleich_2 = compare(
    groups= gruppe2,
    out_dir= RUN_PATH,
)
print(f"{len(vergleich_1) + len(vergleich_2)} Vergleiche geschrieben nach "
      f"{RUN_PATH}")

# --- 6. Laufmetadaten ---
stufen = small_stufen + big_stufen

(RUN_PATH / "lauf_metadaten.json").write_text(json.dumps({
    "zeitpunkt": datetime.now().isoformat(timespec="seconds"),
    "git": git_stand(PROJECT_ROOT),
    "host": platform.node(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "eingaben": {"small": str(SMALL_PATH), "big": str(BIG_PATH)},
    "scorer": scorer,
    "fingerabdruecke": {sc.name: sc.fingerprint for sc in scorers},
    "filter": [type(f).__name__ for f in filters],
    "filterstufen": stufen,
}, indent=2, ensure_ascii=False), encoding="utf-8")

print("\n=== Kaskaden ===")
for st in stufen:
    print(f"  {st['satz']:16s} {st['stufe']:18s} {st['n']:>8d}")