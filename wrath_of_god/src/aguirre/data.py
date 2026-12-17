"""Rohdaten und Dataset/Dataloader.

Abschnitt 1: Sequenzen laden und filtern
lesen und bau von fasta-dateien fuer
mmseqs2 Verwandschaftsberechnung.

Abschnitt 2: mmseqs2-suchalgorithmus, Clustern und splitting von
Trainingsdatenset nach offiziellen Repository von torres et al (siehe
data / torres_train_sequences.csv). Setsplits in 80%, 10%, 10% Training,
Validierung und Test.

Abschnitt 3: Datenkoordinieren: Berechnete ESM-2 Embeddings (aus 8M und
650M ESM-2-Model) der gespliteten Sets verwalten Standardisierung der
Trainingsdaten und moeglichkeit Standardisierung rueckgaengig fuer
sampler.py zu machen.

Wichtig: Embeddings werden einmal vorberechnet und im cache gespeichert
fuer Rechenzeitersparnis
"""


# === 0 Importe ===

# Extern:
import torch
from torch.utils.data import Dataset
from pathlib import Path
import pandas as pd
import numpy as np
import subprocess
import tempfile

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# Aus Projekt:
from aguirre.config import DATA_DIR, PROJECT_ROOT, CACHE_DIR, TRACKED_DIR, Config
config = Config()


# === 1 FASTA und mmseqs ===

def write_fasta(data: list[str], path: str | Path):
    """Baut aus einer Liste von Peptidsequenzen eine Fasta-Datei"""

    with open(path, "w") as datei:
        for i, seq in enumerate(data): 
            # "_" Fuer spaeteren Split bei der Wiederfindung
            header = f">AMP_{i}\n"
            sequence = f"{seq}\n"
            datei.write(header)
            datei.write(sequence)
    return path

def read_fasta(path) -> tuple[list[str], list[str]]:
    """Liest eine FASTA GIbt (ids, Sequences in
    dateireihenfolge zurueck)
    """
    ids = []
    seqs = [] #ids, Sequences
    with open(path, "r") as data:
        for col in data:
            if col.startswith(">"):
                id_sequence = col.strip().removeprefix(">")
                ids.append(id_sequence)
            else:
                sequence = col.strip()
                seqs.append(sequence)
    if len(ids) != len(seqs):
        raise ValueError(
            "Achtung, Verschiebung durch Zeilenumbrueche in der Fasta")
    return ids, seqs


M8_SPALTEN = ["query", "target", "fident", "alnlen", "qlen",
              "tlen", "qcov", "tcov", "evalue", "bits"]

def run_mmseqs_search(
    query_fasta_path: str | Path,
    out_path: str | Path,
    tmp_dir: str | Path,
    target_fasta_path: str | Path | None = None,
    *,
    sensitivity: float = 7.5,
    evalue: float = 10000,
    max_seqs: int = 10000,
    kmer_len: int = 5,
    spaced_kmer_mode: int = 0,
    coverage_rate: float = 0.5,
    mask: int = 0,
    cov_mode: int = 5,
    extra_args: list[str] | None = None,
) -> Path:
    """MMseqs2-Suche Query gegen Target. Gibt den Pfad zur
    .m8-Datei zurueck.

    target_fasta_path = None -> Suche gegen sich selbst (All-gegen-All,
    fuers Clustering). Dann enthaelt die .m8 auch Selbsttreffer (query
    == target, fident 1.0); wer Paare auswertet, muss die herausfiltern.

    Ausgabespalten (--format-output, fest):
        query, target, fident, alnlen, qlen, tlen, qcov, tcov,
        evalue, bits
    fident ist ein Bruch in [0, 1], KEINE Prozentzahl, und bezieht sich
    auf den ausgerichteten Bereich nicht auf die volle Sequenzlaenge.
    """
    # --- Input in Paths aendern ---
    query_fasta_path = Path(query_fasta_path)
    # Pfad muss auf eine Datei zeigen. z.B DATA_DIR / "test_hits.m8"
    out_path = Path(out_path)
    tmp_dir = Path(tmp_dir)

    tmp_dir.mkdir(parents = True, exist_ok = True)
    out_path.parent.mkdir(parents= True, exist_ok= True)

    if target_fasta_path is None:
        target_fasta_path = query_fasta_path
    else:
        target_fasta_path = Path(target_fasta_path)

    # --- Command ---
    # mmseqs easy-search  <fasta>  <fasta>  <out.m8>  <tmp_dir>  -s 7.5  -e
    # 10000  --max-seqs 2000
    with tempfile.TemporaryDirectory(dir= tmp_dir) as process_dir:
        cmd = [
            "mmseqs", 
            "easy-search", 
            str(query_fasta_path), 
            str(target_fasta_path), 
            str(out_path), 
            str(process_dir), 
            "-s",
            str(sensitivity),
            "-e",
            str(evalue),
            "--max-seqs",
            str(max_seqs),
            "-k",
            str(kmer_len),
            "--spaced-kmer-mode",
            str(spaced_kmer_mode),
            "--mask", 
            str(mask),
            "--cov-mode",
            str(cov_mode),
            "-c",
            str(coverage_rate),
            "--format-output",
            "query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits",]
        
        if extra_args:
            cmd += extra_args
        
        # --- run & return ---
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"mmseqs fehlgeschlagen:\n{res.stdout}\n{res.stderr}")
    return out_path


# === 2 Clustern und Splitten ===

class ClusterSplitter():
    """Clustert AMP-Sequenzen ueber Zusammenhangskomponenten und
        verteilt ganze Cluster auf train/val/test."""
    def __init__(self, pairs: pd.DataFrame, ids, min_ident=0.3):
        """pairs: DataFrame mit query, target, ident
        (bereits gefiltert).
        ids:   alle Sequenz-IDs aus der FASTA, auch partnerlose.
        """
        pairs = pairs[pairs["ident"] >= min_ident]
        self.pairs = pairs # Dataframe aus M8-Datei, mit query, target, ident
        self.ids = ids # Liste aus read_fasta
        self.min_ident = min_ident

        self.labels = None # Clusterlabels (jedes Cluster eine ID)
        self.threshold = None 
        self.id_to_idx, self.idx_to_id = self._build_index()

    
    def _build_index(self):
        """IDs <-> 0..n-1. Setzt self.id_to_idx und self.idx_to_id."""
        idx_to_id = sorted(self.ids) # Von zeilennummer zu AMP-ID
        #Dicitonairy fuer Uebersetzung {AMP: i}
        id_to_idx = {key: item for item, key in enumerate(sorted(self.ids))}
        return id_to_idx, idx_to_id    

    def build_graph(self, t):
        """Kanten bauen -> csr_matrix Gibt die Adjavanzmatrix zurueck"""
        if t < self.min_ident: #Guard, damit Kanten nicht fehlen
            raise ValueError(
                f"t={t} liegt unter min_ident={self.min_ident} - Kanten "
                f"fehlen")
        
        n = len(self.idx_to_id)
        shape = (n,n) # Shape fuer csr_matrix, sonst wird groesste ID verwendet
        # DataFrame gefiltert mit threshold
        kanten = self.pairs[self.pairs["ident"] >= t]
        #Uebersetzung:
        #Map ersetzt jeden Wert durch das Dict-Item
        rows = kanten["query"].map(self.id_to_idx).to_numpy()
        cols = kanten["target"].map(self.id_to_idx).to_numpy()

        data = np.ones(len(rows), dtype= np.int8)
        # Sparsematrix in groesse shape = (n,n)
        A = csr_matrix((data, (rows, cols)), shape= shape)
        #Symmetrisieren da MMseqs2 Suche nicht symmetrisch ist
        A = A.maximum(A.T)
        return A

    def cluster(self, t):
        """Setzt self.labels, self.threshold."""
        A = self.build_graph(t)
        # Directed False ist hier redundant, weil Graph schon symmetrisch in
        # build_graph
        n_comp, labels = connected_components(
    csgraph = A, directed = False, return_labels = True)
        self.labels = labels # Cluster labels
        self.threshold = t 
        return n_comp, labels

    def summary(self):
        """Bestimmung der Clustergroessen"""
        #==Guardian==
        if self.labels is None:
            raise RuntimeError("erst cluster(t) aufrufen")

        # Fuer jeden Cluster die Anzahl an AMPs im Cluster
        sizes = np.bincount(self.labels)

        summary_dict = {
            "threshold": self.threshold,
            "n_components": len(sizes),
            "largest": sizes.max(),
            "largest_share": sizes.max() / sizes.sum(),
            "n_singletons": (sizes == 1).sum(),
            "median": np.median(sizes),
            "top10": np.sort(sizes)[::-1][:10],
        }
        return summary_dict

    def assign_split(self, ratios=(0.8, 0.1, 0.1), mode="greedy", seed=0):
        """Ordnet die Cluster nach First-Fit Decreasing in
        Train/Test/Val Sets ein.
        """

        # Guardian
        if self.labels is None:
            raise RuntimeError("erst cluster(t) aufrufen")
        
        if not np.isclose(sum(ratios), 1.0):
            raise ValueError(f"ratios summieren zu {sum(ratios)}, nicht 1.0")

        # Fuer jeden Cluster die Anzahl an AMPs im Cluster
        sizes = np.bincount(self.labels)
        n_total = sizes.sum()
        targets = np.array(ratios) * n_total # Wie viele AMPs pro Set?

        rng = np.random.default_rng(seed)
        tiebreak = rng.random(len(sizes))
        #Reihenfolge Index der Cluster nach ihrer Groesse
        order = np.lexsort((tiebreak, -sizes))

        #Buchhaltung:
        filled = np.zeros(len(ratios)) #Startwert fuer gefuellte Sets
        cluster_to_split = np.zeros(
    len(sizes), dtype = np.int8) #Zeros, Anzahl = Cluster

        #Schleife:
        for c in order:
            deficit = targets - filled # Wie viel AMPs pro Set sind noch uebrig?
            # Welches Set hat die meisten AMPs zu besetzen
            j = np.argmax(deficit)
            # Jeder Cluster wird dem Set mit dem meisten AMPs zugeordnet
            cluster_to_split[c] = j
            # Set mit hoechsten Bedarf wird gefuellt mit ganzen Cluster
            filled[j] += sizes[c]
        split_per_node = cluster_to_split[self.labels] # 
        # DataFrame
        namen = np.array(["train", "val", "test"])
        split_namen = namen[split_per_node]

        df = pd.DataFrame({
            "id": self.idx_to_id,
            "cluster": self.labels,
            "split": split_namen,
        })
        return df


# === 3 Dataset ===

class Data_coordinator(Dataset):
    """Liefert vorberechnete ESM-Embeddings + Padding-Maske."""

    def __init__(self, split: str, cfg: Config, standardize: bool = False):

        if split not in {"train", "val", "test"}:
            raise ValueError(
                f"Es gibt kein DataSet mit split {split}"
            )

        #Data Laden
        EMBEDDING_PATH = CACHE_DIR / f"{split}-Set_{cfg.esm_model_name}_L{cfg.pep_max_len}.pt"
        daten = torch.load(EMBEDDING_PATH)
        emb, lengths, ids = daten["emb"], daten["lengths"], daten["ids"]
        assert emb.shape[2] == cfg.embed_dim, "Embedding-Dimensionen stimmen nicht ueberein."
        assert lengths.shape[0] == len(
            ids), "Dateien bei Embedding verrutscht."

        # Standardiesierung
        if standardize is True:
            STANDARDS_PATH = TRACKED_DIR / f"standards_{cfg.esm_model_name}_L{cfg.pep_max_len}.csv"
            standards = pd.read_csv(
    filepath_or_buffer= STANDARDS_PATH, header = 0)
            mean = torch.tensor(
    standards["mean"].to_numpy(),
     dtype=torch.float32) #Nur die Werte des dataframe aufrufen
            std = torch.tensor(
    standards["std"].to_numpy(),
     dtype= torch.float32)
            assert emb.shape[2] == mean.shape[0], "Standards passen nicht zu Embeddings"

            emb_s =emb.sub_(mean).div_(std)
            # Padding/valid durch Valid-Maske zuruecksetzen
            maske = torch.arange(cfg.pep_max_len).unsqueeze(
                0) < lengths.unsqueeze(-1)
            emb_s *= maske.unsqueeze(-1)
            embedding = emb_s
        else: 
            embedding = emb
            mean = None
            std = None

        #Instanzen
        self.split = split
        self.cfg = cfg
        self.standardize = standardize
        self.emb = embedding
        self.lengths = lengths
        self.ids = ids
        self.mean = mean
        self.std = std


    def __getitem__(self, i):
        return self.emb[i], self.lengths[i]

    def __len__(self):
        return self.emb.shape[0]

    def destandardize(self, x: torch.Tensor):
        if self.standardize is True:
            mean = self.mean.to(x.device)
            std = self.std.to(x.device)
            out = x * std + mean
            return out.cpu()
        else:
            return x.cpu()


# === 4 Plot ===

class ClusterGraphPlot():
    """Zeichnet die Cluster eines ClusterSplitter als Graph."""

    def __init__(self, cs: ClusterSplitter, seed: int = 0,
                 seitenverhaeltnis: float = 1.5):
        """cs: ClusterSplitter mit Paaren und IDs. seed: fuer
        reproduzierbare Layouts.
        """
        self.cs = cs
        self.seed = seed
        # Breite / Hoehe der gepackten Gesamtflaeche
        self.seitenverhaeltnis = seitenverhaeltnis
        # Cache {(t, nach_split): (pos, kanten, labels)}, das Layout ist der
        # teure Schritt
        self.layouts = {}

    def edges(self, t: float) -> pd.DataFrame:
        """Ungerichtete Kanten mit ident >= t als Indexpaare (a,
        b, ident).
        """
        k = self.cs.pairs[self.cs.pairs["ident"] >= t]
        q = k["query"].map(self.cs.id_to_idx).to_numpy()
        z = k["target"].map(self.cs.id_to_idx).to_numpy()
        # MMseqs2 liefert a->b und b->a mit unterschiedlichem
        # ident. Pro Paar gilt das Maximum, analog zu
        # A.maximum(A.T) in build_graph.
        kanten = pd.DataFrame({
            "a": np.minimum(q, z),
            "b": np.maximum(q, z),
            "ident": k["ident"].to_numpy(),
        })
        return kanten.groupby(["a", "b"], as_index=False)["ident"].max()

    def layout(self, t: float, split: np.ndarray |
               None = None) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
        """Force-Layout je Cluster, Cluster gepackt. Mit split getrennte
        Bloecke je Set.

        Gibt pos (n, 2), Kanten und Clusterlabels zurueck.
        """
        schluessel = (t, split is not None)
        if schluessel in self.layouts:
            return self.layouts[schluessel]
        import random
        import igraph as ig
        random.seed(self.seed) # igraph nutzt den Zufallsgenerator von Python

        _, labels = self.cs.cluster(t)
        kanten = self.edges(t)
        n = len(labels)
        sizes = np.bincount(labels) # Knoten pro Cluster

        # Knoten und Kanten nach Cluster gruppieren. Beide Enden einer
        # Kante liegen per Definition im selben Cluster.
        knoten_order = np.argsort(labels, kind="stable")
        knoten_start = np.concatenate([[0], np.cumsum(sizes)])
        k_label = labels[kanten["a"].to_numpy()]
        kanten_order = np.argsort(k_label, kind="stable")
        kanten_start = np.concatenate(
            [[0], np.cumsum(np.bincount(k_label, minlength=len(sizes)))])
        a_all = kanten["a"].to_numpy()
        b_all = kanten["b"].to_numpy()
        w_all = kanten["ident"].to_numpy()

        # 1) Lokales Layout je Cluster, skaliert auf eine Box mit Seite
        #    sqrt(Groesse). Damit ist die Knotendichte in allen
        #    Clustern gleich.
        lokal = np.zeros((n, 2))
        # globaler Index -> Index im Cluster
        lokal_idx = np.empty(n, dtype=np.int64)
        for c in np.flatnonzero(sizes > 1):
            knoten = knoten_order[knoten_start[c]:knoten_start[c + 1]]
            lokal_idx[knoten] = np.arange(len(knoten))
            ki = kanten_order[kanten_start[c]:kanten_start[c + 1]]
            g = ig.Graph(n=len(knoten), edges=np.column_stack(
                [lokal_idx[a_all[ki]], lokal_idx[b_all[ki]]]).tolist())
            xy = np.array(
    g.layout_fruchterman_reingold(
        weights=w_all[ki]).coords) # (n_c, 2)
            xy -= np.median(xy, axis=0)
            # Normierung auf das 98. Perzentil des Radius. Einzelne
            # Ausreisser wuerden sonst den Kern stauchen; sie werden auf
            # den Boxrand gezogen.
            rad = np.linalg.norm(xy, axis=1) # (n_c,)
            r = max(np.quantile(rad, 0.98), 1e-9)
            xy *= np.minimum(1.0, r / np.maximum(rad, 1e-9))[:, None]
            lokal[knoten] = xy / (2 * r) * np.sqrt(len(knoten)) # Radius <= s/2

        # 2) Reihenfolge der Cluster. Ohne split nach Groesse
        #    absteigend, mit split ein Block je Set, innerhalb des
        #    Blocks nach Groesse.
        if split is None:
            bloecke = [np.lexsort((np.arange(len(sizes)), -sizes))]
        else:
            # Alle Knoten eines Clusters liegen im selben Set, der
            # erste genuegt.
            # (n_cluster,)
            cluster_split = split[knoten_order[knoten_start[:-1]]]
            bloecke = []
            for name in ("train", "val", "test"):
                c = np.flatnonzero(cluster_split == name)
                bloecke.append(c[np.lexsort((c, -sizes[c]))])

        # 3) Packen: Reihen (Shelves), in jeder Reihe Spalten, in denen
        #    kleinere Cluster uebereinander stapeln. Jeder Block beginnt
        #    eine neue Reihe.
        seite = np.sqrt(sizes)
        pad = 0.5
        breite = max(
    np.sqrt(
        ((seite + pad) ** 2).sum() * self.seitenverhaeltnis),
         seite.max())
        zentren = np.zeros((len(sizes), 2))
        y_reihe = 0.0
        for block in bloecke:
            reihe_h = spalte_x = spalte_w = spalte_y = None
            for c in block:
                s = seite[c]
                if reihe_h is None:                                   # erste Reihe des Blocks
                    reihe_h, spalte_x, spalte_w, spalte_y = s, 0.0, s, 0.0
                elif spalte_y + s <= reihe_h + 1e-9:                  # passt unter die aktuelle Spalte
                    pass
                elif spalte_x + spalte_w + pad + s <= breite:         # neue Spalte in dieser Reihe
                    spalte_x, spalte_w, spalte_y = spalte_x + spalte_w + pad, s, 0.0
                else:                                                 # neue Reihe
                    y_reihe -= reihe_h + pad
                    reihe_h, spalte_x, spalte_w, spalte_y = s, 0.0, s, 0.0
                zentren[c] = (spalte_x + s / 2, y_reihe - spalte_y - s / 2)
                spalte_y += s + pad
            if reihe_h is not None:
                y_reihe -= reihe_h + 3 * pad # Luecke zwischen den Bloecken

        pos = lokal + zentren[labels] # (n, 2)
        self.layouts[schluessel] = (pos, kanten, labels)
        return pos, kanten, labels

    def plot(self, t: float, split: np.ndarray | None = None, faerben: bool = True,
             farben: dict[str, str] | None = None, breite_inch: float = 6.3,
             knoten_groesse: float = 0.6, kanten_breite: float = 0.15,
             alpha_bereich: tuple[float, float] = (0.02, 0.35)):
        """Zeichnet den Clustergraph bei Schwelle t.

        Mit split wird je Set ein eigener Block gepackt. faerben =
        False zeichnet diese Anordnung einfarbig, die Abbildungen
        bleiben vergleichbar.
        """
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.lines import Line2D

        if farben is None:
            # Tol muted aus der Config: gruen, rose, indigo.
            f = Config().plot_farben
            farben = {"knoten": f[3], "train": f[3], "val": f[5], "test": f[0]}
        pos, kanten, labels = self.layout(t, split=split)

        # (2,) Breite, Hoehe in Layout-Einheiten
        spanne = np.ptp(pos, axis=0) + 2.0
        fig, ax = plt.subplots(
    figsize=(
        breite_inch, breite_inch * spanne[1] / spanne[0]))

        # Kanten: Transparenz steigt linear mit ident von t bis 1.
        a, b = kanten["a"].to_numpy(), kanten["b"].to_numpy()
        segmente = np.stack([pos[a], pos[b]], axis=1) # (E, 2, 2)
        anteil = (kanten["ident"].to_numpy() - t) / max(1.0 - t, 1e-9)
        rgba = np.zeros((len(kanten), 4)) # (E, 4)
        rgba[:, :3] = 0.2
        rgba[:, 3] = alpha_bereich[0] + (alpha_bereich[1] - alpha_bereich[0]) * np.clip(anteil, 0, 1)
        ax.add_collection(LineCollection(segmente, colors=rgba, linewidths=kanten_breite,
                                         rasterized=True, zorder=1))

        if split is None or not faerben:
            c = farben["knoten"]
        else:
            c = pd.Series(split).map(farben).to_numpy()
        ax.scatter(pos[:, 0], pos[:, 1], s=knoten_groesse, c=c, linewidths=0,
                   rasterized=True, zorder=2)

        if split is not None and faerben:
            ax.legend(handles=[Line2D([], [], marker="o", ls="", markersize=4, color=farben[k], label=k)
                               for k in ("train", "val", "test")],
                      loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                      frameon=False, fontsize=8) # unter der Zeichenflaeche, deckt keine Knoten zu

        sizes = np.bincount(labels)
        ax.set_title(f"ident $\\geq$ {t:.2f}: {len(sizes)} Cluster, "
                     f"groesstes {sizes.max()} Sequenzen, "
                     f"{(sizes == 1).sum()} Singletons",
                     fontsize=9)
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.margins(0.01)
        ax.axis("off")
        return fig, ax
