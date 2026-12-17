"""09: Generative Inferenz fuer das 8M-Modell, Lauf "aguirre-small".

Erzeugt 50.000 Sequenzen aus dem 8M-Lauf als Gegenstueck zu den 50.000
aus dem 650M-Lauf (08_sample.py), mit identischen Einstellungen.

IN  : runs/train_aguirre-small_<datum>/final.pt
      data/cache/train-Set_esm2_t6_8M_UR50D_L50.pt       (Laengenverteilung)
      data_tracked/standards_esm2_t6_8M_UR50D_L50.csv
OUT : runs/train_aguirre-small_<datum>/samples/<tag>_n<N>.faa
      runs/train_aguirre-small_<datum>/samples/<tag>_n<N>.csv

Aufruf:
    python scripts/09_sample_8M.py --run runs/train_aguirre-small_2026-11-15_1430 -n 50000
    python scripts/09_sample_8M.py --run runs/... -n 1024 --batch-size 512 --chunk 512

Eigenes Skript statt 08_sample.py, obwohl Sampler.load() die
Modellgroesse aus dem Checkpoint liest: dieses hier prueft nach dem
Laden, dass der Checkpoint wirklich das 8M-Modell beschreibt, und bricht
sonst ab. Ohne die Pruefung legte ein versehentliches --run <650M-Lauf>
650M-Sequenzen unter einem 8M-Dateinamen ab, und der Vergleich waere
still falsch.

Alle Einstellungen kommen aus den Config-Defaults
(src/aguirre/config.py) und sind mit dem 650M-Lauf identisch. Die
Defaults bleiben auf 650M stehen; das Modell kommt beim Training ueber
--esm 8M und steckt danach im Checkpoint.

Batchgroesse 512 statt 256 wie in 08, weil das 8M-Netz D=320 und 6
Layer hat statt D=1280 und 33. Die Laufzeit haengt an der ANZAHL der
Batches, weil jeder Batch die volle Reverse-Kette ueber 1000
Zeitschritte laeuft (kein DDIM, siehe diffusion.py). Groessere Batches
sind der einzige Hebel.

Laengen werden einmal mit --seed gezogen und blockweise aufgeteilt,
unabhaengig von --chunk; die Embeddings bekommen pro Block seed +
Blocknummer, weil sample_embeddings() den globalen torch-RNG setzt.
Batch- und Blockgroesse gehoeren damit zum Reproduktionsrezept. Jeder
Block wird sofort angehaengt, ein Abbruch kostet also nur den letzten,
ein --resume gibt es nicht.

FASTA-Header ">gen_00001" mit fuenf Stellen, nicht ">AMP_i" aus
data.write_fasta(), das bezeichnet die echten Trainingssequenzen.
"""


# === 0 Importe ===

# Extern:
import argparse
import time
from pathlib import Path

# Aus Projekt:
from aguirre.sampler import Sampler

ERWARTETES_MODELL = "esm2_t6_8M_UR50D"
ERWARTETE_DIM = 320


# === 1 Argumente ===

def parse_args():
    p = argparse.ArgumentParser(
        description="Sequenzen aus dem 8M-Lauf (aguirre-small) generieren.")
    p.add_argument("--run", required=True,
                   help="Lauf-Ordner, z.B. "
                        "runs/train_aguirre-small_2026-11-15_1430")
    p.add_argument("--tag", default="final",
                   help='Checkpoint: "final" | "best" | "last" (Default: '
                        'final)')
    p.add_argument("-n", type=int, required=True, dest="n",
                   help="Anzahl zu generierender Sequenzen")
    p.add_argument("--batch-size", type=int, default=512,
                   help="Sequenzen pro Reverse-Kette (Default 512)")
    p.add_argument("--chunk", type=int, default=1000,
                   help="Sequenzen pro Schreibblock (Default 1000)")
    p.add_argument("--length-source", default="train",
                   choices=["train", "val", "test", "uniform"],
                   help="Laengenverteilung (Default train = empirisch)")
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--out", default=None,
                   help="Basisname ohne Endung (Default: "
                        "<run>/samples/<tag>_n<N>)")
    p.add_argument("--no-standardize", action="store_true",
                   help="nur fuer Laeufe, die mit --no-standardize trainiert "
                        "wurden")
    p.add_argument("--no-ema", action="store_true",
                   help="rohe Gewichte statt EMA -- fast immer falsch")
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true",
                   help="vorhandene Ausgabedateien ueberschreiben")
    p.add_argument("--kein-modellcheck", action="store_true",
                   help="Pruefung auf 8M abschalten -- nur bewusst benutzen")
    return p.parse_args()


# === 2 Sampling ===

def main():
    args = parse_args()
    run = Path(args.run)

    out_base = Path(args.out) if args.out else run / "samples" / f"{args.tag}_n{args.n}"
    fasta_path = out_base.with_suffix(".faa")
    csv_path = out_base.with_suffix(".csv")

    # Vor dem Laden pruefen: ein Stunden-Lauf soll nicht an einer
    # vorhandenen Datei sterben, nachdem er den Checkpoint gelesen hat.
    if not args.force:
        for pfad in (fasta_path, csv_path):
            if pfad.exists():
                raise SystemExit(
                    f"{pfad} existiert schon. Mit --force ueberschreiben "
                    "oder --out anders setzen."
                )
    out_base.parent.mkdir(parents=True, exist_ok=True)

    sampler = Sampler.load(
        run,
        tag=args.tag,
        standardize=not args.no_standardize,
        use_ema=not args.no_ema,
        device=args.device,
    )

    # --- Absicherung: ist das wirklich der 8M-Lauf? ---
    cfg = sampler.cfg
    if not args.kein_modellcheck:
        if cfg.esm_model_name != ERWARTETES_MODELL or cfg.embed_dim != ERWARTETE_DIM:
            raise SystemExit(
                f"Dieser Lauf beschreibt {cfg.esm_model_name} mit "
                f"D={cfg.embed_dim}, "
                f"erwartet war {ERWARTETES_MODELL} mit D={ERWARTETE_DIM}.\n"
                f"Fuer das 650M-Modell ist scripts/08_sample.py zustaendig. "
                f"Mit --kein-modellcheck liesse sich das uebergehen -- dann "
                f"landen aber 650M-Sequenzen unter einem 8M-Dateinamen."
            )

    print(sampler, flush=True)
    h = sampler.herkunft
    print(f"Quelle   : {h['quelle']}  (EMA: {h['use_ema']}, "
          f"Epoche: {h['epoch']}, best_val: {h['best_val']})", flush=True)
    print(
    f"Modell   : {cfg.esm_model_name}  D={cfg.embed_dim}  L={cfg.pep_max_len}",
     flush=True)
    print(f"Diffusion: {cfg.objective} / {cfg.loss_type} / "
          f"{cfg.loss_reduction} / "
          f"w(t)={cfg.loss_weight_scheme} gamma={cfg.loss_weight_gamma} / "
          f"{cfg.beta_schedule} / "
          f"T={sampler.diffusion.num_timesteps}", flush=True)

    lengths = sampler.draw_lengths(
    args.n, source=args.length_source, seed=args.seed)
    print(f"Laengen  : {args.length_source}, min {int(lengths.min())}, "
          f"max {int(lengths.max())}, Mittel "
          f"{float(lengths.float().mean()):.1f}", flush=True)
    print(f"Plan     : {args.n} Sequenzen, batch {args.batch_size}, "
          f"Bloecke von {args.chunk}, seed {args.seed}", flush=True)

    fasta_path.write_text("")
    csv_path.write_text("name,length,sequence\n")

    t0 = time.time()
    for block, start in enumerate(range(0, args.n, args.chunk)):
        stop = min(start + args.chunk, args.n)
        namen = [f"gen_{i:05d}" for i in range(start, stop)]

        emb, lens = sampler.sample_embeddings(
            lengths[start:stop],
            batch_size=args.batch_size,
            progress=False,
            seed=args.seed + block,
        )
        df = sampler.decode_embeddings(emb, lens, names=namen,
                                       batch_size=args.batch_size)
        del emb

        with fasta_path.open("a") as fh:
            for name, seq in zip(df["name"], df["sequence"]):
                fh.write(f">{name}\n{seq}\n")
        df.to_csv(csv_path, mode="a", header=False, index=False)

        dt = time.time() - t0
        rate = stop / dt
        rest = (args.n - stop) / rate
        print(f"[{stop:>6}/{args.n}]  {dt / 60:7.1f} min  |  "
              f"{rate * 3600:7.0f} Seq/h  |  Restzeit ~{rest / 3600:5.2f} h",
              flush=True)

    print(f"\nFertig in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"FASTA    : {fasta_path}", flush=True)
    print(f"CSV      : {csv_path}", flush=True)


if __name__ == "__main__":
    main()
