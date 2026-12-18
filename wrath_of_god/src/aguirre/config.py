"""Abschnitt 0: Zentrale Konfiguration.

Eine einzige Dataclass, die alle Hyperparameter und Pfade haelt. Jede
andere Klasse bekommt sie im Konstruktor uebergeben. Damit ist ein
Trainingslauf vollstaendig durch ein Config-Objekt beschrieben und
reproduzierbar, sobald du es als YAML mitschreibst.

Zu befuellen (Vorschlag, Gruppen):
    Daten      : data_path, min_len, max_len, val_split, seed
    Modell     : esm_model_name, embed_dim, pep_max_len, n_esm_layers
    Diffusion  : timesteps, beta_schedule, objective, loss_type
    Training   : batch_size, lr, n_epochs, ema_decay, device
    Pfade      : run_dir, cache_dir

Methoden, die du brauchen wirst:
    to_yaml(path)    -- Config neben den Checkpoint schreiben
    from_yaml(path)  -- Lauf spaeter exakt rekonstruieren
"""


# === Importe ===

from dataclasses import dataclass, asdict, fields
from pathlib import Path
import torch
import yaml


# === Modulkonstanten ===

# resolve macht aus einem relativen (zu dieser Config!), einen Absoluten
# pfad. parents[3] geht vier Verzeichnisse zurueck -> FuE_Masterarbeit
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Rohdaten aus Torres-Repo
DATA_RAW = PROJECT_ROOT / "Torres_Model" / "note" / "eval" / "train_eval.csv"

# Arbeitsverzeichnisse
DATA_DIR = PROJECT_ROOT / "wrath_of_god" / "data"
CACHE_DIR = DATA_DIR/ "cache"
RUNS_DIR = PROJECT_ROOT / "wrath_of_god" / "runs"
TMP_DIR = PROJECT_ROOT / "wrath_of_god" / "tmp"
SPLIT_DIR = PROJECT_ROOT / "wrath_of_god" / "splits"
TRACKED_DIR = PROJECT_ROOT / "wrath_of_god" / "data_tracked"
DB_CACHE_DIR = DATA_DIR / "cache" / "DBs"
DB_EXTERN_DIR = TRACKED_DIR / "extern"
RESULTS_DIR = PROJECT_ROOT / "wrath_of_god" / "results"
EVAL_SET_DIR = TRACKED_DIR / "eval_sets"

def _yaml_safe(obj):
    """Rekursiv yaml-taugliche Typen erzwingen: Path -> str, Tupel
    -> Liste.

    """
    if isinstance(obj, dict):
        return {k: _yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yaml_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


# === Configurations ===

@dataclass
class Config:
    """Alle Hyperparameter an einer Stelle."""
    # --- Grunlegendes ---

    seed: int = 666
    AS_alphabet: str = "LAGVSERTIDPKQNFYMHWC"
    # "esm2_t33_650M_UR50D" oder "esm2_t6_8M_UR50D"
    esm_model_name: str = "esm2_t33_650M_UR50D"
    embed_dim: int = 1280 # 1280 oder 320
    pep_max_len: int = 50
    pep_min_len: int = 6 # Gesetzt fuer 
    lower_seq2_threshold: float = 0.3 # Spart Rechenzeit
    upper_seq2_threshold: float = 0.75 #
    device: str = (
        "cuda" if torch.cuda.is_available() 
        else "mps" if torch.backends.mps.is_available() 
        else "cpu"
        )
    
    # --- Architektur ---
    n_esm_layers: int | None = None
    
    # --- Schedule ---
    timesteps: int = 1000
    time_cond: str = "per_position"   # Kann "per_position" oder "global" sein
    beta_schedule: str = "cosine"     # "cosine" | "linear"
    objective: str = "pred_x0"        # "pred_x0" | "pred_noise" | "pred_v"
    loss_type: str = "l2"             # "l2" | "l1"
    loss_reduction: str = "sequence"  # "sequence", "none" oder "token"
    loss_weight_scheme: str = "min_snr"         # "none" | "p2" | "min_snr"
    # Fuer Stabilisierung von Loss-Skala, fuehrt jedoch zu Batchweiser
    # Renomierung.
    loss_weight_normalize: bool = True
                                       # Bei grossen Bachtes
                                       # kein Unterschied zur
                                       # Globel Renomierung.
    # P2/min_snr-Korrektur nach Choi et al. 2022, Torresdefault: 0 fuer P2 = 1
    # fuer min_snr = 5
    loss_weight_gamma: float = 5.0
    loss_weight_k: float = 1.0         # Numerische Stabilitaet bei P2-Korrektur

    # --- Trainer ---
    batch_size: int = 16
    learning_rate: float = 1e-4
    n_epochs: int = 100                # Torres Default ist 102
    ema_decay: float = 0.995
    shuffle: bool = True
    eval_subset_fract: float = 0.2
    eval_subset_max: int = 350
    eval_subset_min: int = 100
    eval_t_grid: int = 20              # Stuetzstellen des festen t-Rasters in der Eval
    #train_num_steps: float = 1e5
    adam_betas: tuple[float, float] = (0.9, 0.99)
    max_grad_norm: float = 1.0
    ema_update_every: int = 1

    # --- Evaluation ---
    # "hugohrban/progen2-medium" oder "hugohrban/progen2-small"
    progen_model_name: str = "hugohrban/progen2-medium"
    progen_batch_size: int = 32
    # BEWUSST ein anderes Modell als esm_model_name oben: der Generator
    # dekodiert ueber den lm_head des 650M-ESM. Mit demselben Modell zu
    # bewerten hiesse, den eigenen Decoder zu messen. 
    # "esm2_t6_8M_UR50D" oder "esm2_t33_650M_UR50D" oder "esm2_t30_150M_UR50D"
    esm_scorer_model_name: str = "esm2_t30_150M_UR50D"
    esm_scorer_embed_dim: int = 640 # 320 (8M) oder 1280 (650M) oder 640 (150M)

    # Referenz fuer max_ident_bekannt ("aehnelt irgendeinem bekannten
    # AMP"). Default bleibt torres_train.fasta, damit aeltere Skripte
    # unveraendert laufen; Skript 13 stellt auf
    # extern/amps_bekannt.fasta um (alle vier Datenbankquellen). Mit
    # torres_train als Referenz misst man faktisch ein zweites Mal
    # Memorisierung, nicht Neuheit.
    amp_referenz_fasta: Path = TRACKED_DIR / "torres_train.fasta"
    # Referenz fuer max_ident_train ("aehnelt unseren eigenen
    # Trainingsdaten"). Erzeugt von Skript 14 ueber
    # schreibe_split_fasta("train", ...).
    train_referenz_fasta: Path = SPLIT_DIR / "real_amps_train.fasta"
    similarity_max_ident: float = 0.60   # Torres' Kriterium (2)
    similarity_cov_mode: int = 2
    similarity_coverage: float = 0.8
    similarity_evalue: float = 1e-3

    diversity_max_ident: float = 0.40

    scorer_auswahl: tuple[str, ...] = (
    "aa_entropy", "ident_bekannt", "apex", "progen2", "esm2_pppl",
    )

    # --- APEX ---
    apex_bundle_path: Path = DATA_DIR / "models" / "apex_state_dicts.pt"
    apex_device: str = "cpu"        # GRU auf mps erst mit Aequivalenztest freigeben
    apex_batch_size: int = 512
    apex_max_len: int = 50
    apex_inaktiv_schwelle: float = 64.0  

    # --- Plots (Evaluation) ---
    # Tol muted (Paul Tol,
    # https://sronpersonalpages.nl/~pault/colourschemes.pdf), acht der
    # neun Farben. Fuer Farbfehlsichtigkeit ENTWORFEN, nicht
    # nachtraeglich darauf geprueft -- Deuteranopie, Protanopie und
    # Tritanopie stecken im Entwurf des Schemas.
    plot_farben: tuple[str, ...] = (
        "#332288",   # 0  indigo
        "#88CCEE",   # 1  cyan
        "#44AA99",   # 2  teal
        "#117733",   # 3  gruen
        "#DDCC77",   # 4  sand
        "#CC6677",   # 5  rose
        "#882255",   # 6  wein
        "#AA4499",   # 7  purpur -- Reserve, bei sieben Sets ungenutzt
    )
    # Sequenzielle Colormap fuer Heatmaps (Positionsprofile). Ein
    # Farbton von Alternativen: "cividis", "magma".
    plot_cmap: str = "viridis"
    plot_dpi: int = 300                # Aufloesung gespeicherter PNGs
    plot_grid_alpha: float = 0.3       # Deckkraft der Hilfslinien

    # --- Shuffle-Score ---
    # Gehoeren in die Config: to_yaml
   
    shuffle_score_n_perm: int = 50
    shuffle_score_seed: int = 0
    shuffle_score_min_distinct: int = 12_500

    # --- Serialisierung ---
    def to_yaml(self, path: str | Path) -> Path:
        """Config nach YAML schreiben -- die Provenienz eines Laufs.

        Jeder Lauf schreibt seine Config neben die Ergebnisse.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                _yaml_safe(asdict(self)),
                f,
                sort_keys=False,      # Feldreihenfolge der Dataclass behalten
                allow_unicode=True,   # Umlaute lesbar statt \uXXXX
            )
        return path

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Config aus YAML rekonstruieren.

        YAML kennt weder Tupel noch Path.
        """
        with open(Path(path), encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}

        bekannt = {fd.name: fd for fd in fields(cls)}
        unbekannt = sorted(set(d) - set(bekannt))
        if unbekannt:
            raise ValueError(
                f"Unbekannte Felder in {path}: {unbekannt}. Stammt die Datei "
                "aus einer aelteren Config-Version?"
            )

        for name, wert in list(d.items()):
            typ = str(bekannt[name].type)
            if "Path" in typ and isinstance(wert, str):
                d[name] = Path(wert)
            elif typ.startswith("tuple") and isinstance(wert, list):
                d[name] = tuple(wert)
        return cls(**d)