"""13: Deduplizieren und auf eine Zielgroesse auffuellen.

Macht aus einem Sampling-Satz mit Doppelungen einen Satz mit genau
--ziel verschiedenen Sequenzen: Bestand entdoppeln, fehlende Zahl aus
einem Nachzugslauf nachfuellen, Ergebnis als CSV und FASTA schreiben.

IN  : --bestand   CSV mit Spalten name,length,sequence (der 50k-Lauf)
      --nachzug   CSV im gleichen Format, aus einem Lauf mit anderem Seed
                  (mehrfach angebbar, wird in der angegebenen
                  Reihenfolge abgearbeitet)
OUT : <out>.csv   name,length,sequence,herkunft
      <out>.faa   gleiche Reihenfolge
      <out>.json  Protokoll: Zahlen, Dateien, Kollisionsraten
      <out>_entfernt.csv  die als Doppelung entfernten Zeilen, mit Spalte
                  "behalten_als": unter welchem Namen die Sequenz im
                  Ergebnis steht. Damit sind die Luecken in der
                  gen_-Nummerierung aufloesbar.

Aufruf:
    Nur entdoppeln, ohne Nachzug -> braucht keinen Cluster
    python scripts/13_dedup_topup.py \
        --bestand results/50k_samples/ampdiffusion_650M_50k.csv \
        --ziel 0 \
        --out results/50k_dedup/ampdiffusion_650M_dedup

    Auf 50 000 auffuellen
    python scripts/13_dedup_topup.py \
        --bestand results/50k_samples/ampdiffusion_650M_50k.csv \
        --nachzug runs/train_cluster650_2026-11-04_1615/samples/topup_s90000_n2500.csv \
        --ziel 50000 \
        --out results/50k_dedup/ampdiffusion_650M_50k_uniq

Erste N neue Sequenzen in Generierungsreihenfolge. Keine Auswahl nach
Score, keine Laengenbalance, kein Nachjustieren.

Die Rohdateien bleiben, wie sie sind: der entdoppelte Satz ist eine neue
Datei unter --out, damit Veraenderung nachvollziehbar bleiben.

Der Nachzug muss mit einem Seed laufen, der im Bestandslauf nicht
vorkam. sampler.sample_embeddings() setzt den globalen torch-RNG, und
08/09_sample.py geben Block b den Seed seed+b. Ein Nachzug mit schon
verwendetem Seed zieht in Block 0 dasselbe Rauschen wie der Bestand in
Block 1 und liefert bei gleicher Laenge an gleicher Batchposition
dieselbe Sequenz.

Das Protokoll nennt die beobachtete Kollisionsrate des Nachzugs. Liegt
sie deutlich ueber der aus dem Bestand geschaetzten (Anteil der
Singletons), war der Seed zu nah.

Sequenzen aus dem Bestand behalten ihren Namen (gen_NNNNN), nachgezogene
bekommen top_NNNNN, weil ein frischer Lauf wieder bei gen_00000
anfaengt. Die Spalte "herkunft" nennt zusaetzlich die Quelldatei.
"""


# === 0 Importe ===

# Extern:
import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ERWARTETE_SPALTEN = ("name", "length", "sequence")


# === 1 Argumente ===

def parse_args():
    p = argparse.ArgumentParser(
        description="Sampling-Satz entdoppeln und auf eine Zielgroesse "
                    "auffuellen.")
    p.add_argument("--bestand", required=True, type=Path,
                   help="CSV des Hauptlaufs (name,length,sequence)")
    p.add_argument("--nachzug", type=Path, action="append", default=[],
                   help="CSV eines Nachzugslaufs, mehrfach angebbar")
    p.add_argument("--ziel", type=int, default=50000,
                   help="Zielgroesse; 0 = alles nehmen, was verschieden ist "
                        "(Default 50000)")
    p.add_argument("--out", required=True, type=Path,
                   help="Basisname ohne Endung, .csv/.faa/.json werden "
                        "angehaengt")
    p.add_argument("--erlaube-unterdeckung", action="store_true",
                   help="bei zu wenig Nachzug schreiben statt abbrechen")
    p.add_argument("--force", action="store_true",
                   help="vorhandene Ausgabedateien ueberschreiben")
    return p.parse_args()


# === 2 Helfer-Funktionen ===

def lade(pfad: Path) -> pd.DataFrame:
    """CSV laden, Pflichtspalten pruefen, Sequenzen normalisieren."""
    if not pfad.is_file():
        raise SystemExit(f"{pfad} fehlt.")
    df = pd.read_csv(pfad)
    fehlend = [s for s in ERWARTETE_SPALTEN if s not in df.columns]
    if fehlend:
        raise SystemExit(
            f"{pfad}: Spalten {fehlend} fehlen, vorhanden: {list(df.columns)}")
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    leer = df["sequence"].isin(("", "NAN")) | df["sequence"].isna()
    if leer.any():
        raise SystemExit(f"{pfad}: {int(leer.sum())} leere Sequenzen.")
    return df


def singleton_anteil(df: pd.DataFrame) -> float:
    """Good-Turing: geschaetzte Wahrscheinlichkeit, dass eine Ziehung
    neu ist.
    """
    zaehl = df["sequence"].value_counts()
    return float((zaehl == 1).sum() / len(df))


# === 3 Entdopplung ===

def main():
    args = parse_args()

    csv_out = args.out.with_suffix(".csv")
    faa_out = args.out.with_suffix(".faa")
    json_out = args.out.with_suffix(".json")
    weg_out = args.out.with_name(args.out.name + "_entfernt.csv")

    if not args.force:
        for pfad in (csv_out, faa_out, json_out, weg_out):
            if pfad.exists():
                raise SystemExit(
                    f"{pfad} existiert schon. --force oder --out anders "
                    f"setzen.")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # --- Bestand entdoppeln, erstes Vorkommen in Dateireihenfolge behalten ---
    bestand = lade(args.bestand)
    best_uniq = bestand.drop_duplicates(
    subset="sequence",
    keep="first").reset_index(
        drop=True)
    best_weg = len(bestand) - len(best_uniq)
    p_neu = singleton_anteil(bestand)

    # Welche Zeile wurde wegen welcher entfernt. Das ist die einzige
    # Zuordnung, die es gibt: nachgezogene Sequenzen ersetzten keine
    # bestimmte Position, sie fuellen nur die Zahl auf.
    karte = dict(zip(best_uniq["sequence"], best_uniq["name"]))
    entfernt = bestand[bestand.duplicated(
        subset="sequence", keep="first")].copy()
    entfernt["behalten_als"] = entfernt["sequence"].map(karte)
    print(f"Bestand  : {args.bestand}")
    print(f"           {len(bestand)} Ziehungen -> {len(best_uniq)} "
          f"verschieden "
          f"({len(best_uniq) / len(bestand):.2%}), {best_weg} entfernt")
    print(f"           P(Ziehung neu) nach Good-Turing: {p_neu:.4f}")

    ziel = args.ziel if args.ziel > 0 else len(best_uniq)
    fehlen = max(0, ziel - len(best_uniq))
    print(f"Ziel     : {ziel}  ->  es fehlen {fehlen}")

    best_uniq = best_uniq.copy()
    best_uniq["herkunft"] = "bestand"
    teile = [best_uniq[["name", "length", "sequence", "herkunft"]]]

    # Bestand + alles bereits Genommene
    gesehen = set(best_uniq["sequence"])
    protokoll_nachzug = []
    genommen_gesamt = 0

    # --- Nachzug, in der angegebenen Reihenfolge ---
    for pfad in args.nachzug:
        if genommen_gesamt >= fehlen:
            print(f"Nachzug  : {pfad} nicht gebraucht, Ziel schon erreicht")
            protokoll_nachzug.append(
                {"datei": str(pfad), "ziehungen": 0, "geprueft": 0, "genommen": 0,
                 "verworfen_bekannt": 0, "verworfen_intern": 0, "ungenutzt": True})
            continue

        nz = lade(pfad)
        zeilen, neu_hier = [], set()
        weg_bekannt = weg_intern = geprueft = 0
        for seq, laenge in zip(nz["sequence"], nz["length"]):
            if genommen_gesamt + len(zeilen) >= fehlen:
                break
            geprueft += 1
            if seq in gesehen:
                weg_bekannt += 1          # schon im Bestand oder frueherem Nachzug
            elif seq in neu_hier:
                weg_intern += 1           # innerhalb dieser Datei doppelt
            else:
                neu_hier.add(seq)
                zeilen.append(seq)

        if zeilen:
            neu = pd.DataFrame({
                "name": [f"top_{i:05d}" for i in
                         range(genommen_gesamt, genommen_gesamt + len(zeilen))],
                "length": [len(s) for s in zeilen],
                "sequence": zeilen,
                "herkunft": pfad.stem,
            })
            teile.append(neu)
            gesehen.update(neu_hier)
            genommen_gesamt += len(zeilen)

        rate = weg_bekannt / geprueft if geprueft else 0.0
        print(f"Nachzug  : {pfad}")
        print(f"           {len(nz)} Ziehungen, {geprueft} geprueft, "
              f"{len(zeilen)} genommen, {weg_bekannt} schon bekannt, "
              f"{weg_intern} intern doppelt")
        print(f"           beobachtete Kollisionsrate: {rate:.4f} "
              f"(erwartet {1 - p_neu:.4f})")
        protokoll_nachzug.append(
            {"datei": str(pfad), "ziehungen": int(len(nz)), "geprueft": int(geprueft),
             "genommen": int(len(zeilen)), "verworfen_bekannt": int(weg_bekannt),
             "verworfen_intern": int(weg_intern),
             "kollisionsrate": round(rate, 5), "ungenutzt": False})

    # --- Zusammenbauen ---
    ergebnis = pd.concat(teile, ignore_index=True)
    ergebnis["length"] = ergebnis["sequence"].str.len()

    if ergebnis["sequence"].duplicated().any():
        raise SystemExit(
            "INTERNER FEHLER: Ergebnis enthaelt doppelte Sequenzen.")
    if ergebnis["name"].duplicated().any():
        raise SystemExit("INTERNER FEHLER: Ergebnis enthaelt doppelte Namen.")

    if len(ergebnis) < ziel:
        noch = ziel - len(ergebnis)
        text = (f"Nur {len(ergebnis)} von {ziel} verschiedenen Sequenzen "
                f"erreicht, "
                f"es fehlen {noch}. Etwa {int(noch / max(p_neu, 1e-9) * 1.5)} "
                f"weitere "
                f"Ziehungen nachlegen oder --erlaube-unterdeckung setzen.")
        if not args.erlaube_unterdeckung:
            raise SystemExit("ABBRUCH: " + text)
        print("WARNUNG: " + text)

    # --- Schreiben ---
    ergebnis.to_csv(csv_out, index=False)
    with faa_out.open("w") as fh:
        for name, seq in zip(ergebnis["name"], ergebnis["sequence"]):
            fh.write(f">{name}\n{seq}\n")

    spalten = ["name", "length", "sequence", "behalten_als"]
    entfernt[spalten].to_csv(weg_out, index=False)

    protokoll = {
        "erzeugt": datetime.now().isoformat(timespec="seconds"),
        "skript": "scripts/13_dedup_topup.py",
        "auswahlregel": "erste N neue Sequenzen in Generierungsreihenfolge",
        "ziel": ziel,
        "bestand": {
            "datei": str(args.bestand),
            "ziehungen": int(len(bestand)),
            "verschieden": int(len(best_uniq)),
            "entfernt": int(best_weg),
            "p_neu_good_turing": round(p_neu, 5),
        },
        "nachzug": protokoll_nachzug,
        "ergebnis": {
            "datei_csv": str(csv_out),
            "datei_faa": str(faa_out),
            "datei_entfernt": str(weg_out),
            "sequenzen": int(len(ergebnis)),
            "aus_bestand": int((ergebnis["herkunft"] == "bestand").sum()),
            "aus_nachzug": int((ergebnis["herkunft"] != "bestand").sum()),
            "laenge_min": int(ergebnis["length"].min()),
            "laenge_median": float(ergebnis["length"].median()),
            "laenge_max": int(ergebnis["length"].max()),
        },
    }
    json_out.write_text(json.dumps(protokoll, indent=2, ensure_ascii=False))

    print(f"\nErgebnis : {len(ergebnis)} verschiedene Sequenzen "
          f"({protokoll['ergebnis']['aus_bestand']} Bestand + "
          f"{protokoll['ergebnis']['aus_nachzug']} Nachzug)")
    print(f"CSV      : {csv_out}")
    print(f"FASTA    : {faa_out}")
    print(f"Entfernt : {weg_out}")
    print(f"Protokoll: {json_out}")


if __name__ == "__main__":
    main()
