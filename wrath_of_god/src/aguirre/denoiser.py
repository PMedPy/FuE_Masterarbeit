"""Abschnitt 5: Das Netz.

Weiss nichts ueber Diffusion: bekommt ein verrauschtes Embedding und
einen Zeitschritt, gibt eine Vorhersage zurueck.

    forward(x, t, padding_mask) -> (B, L, D)
        x             (B, L, D)  verrauschtes Embedding
        t             (B,)       long, Zeitschritt pro Batch-Element
        padding_mask  (B, L)     bool, True = Padding

Reihenfolge: FiLM aus dem Zeitschritt, Padding nullen, Eingangs-MLP,
vortrainierte ESM-2-Layer (Gewichte als Initialisierung mittrainiert),
Residual + LayerNorm, Ausgangs-MLP.

Abweichung zu Torres (gegen Denoise_Transformer in ampdiffusion.py):
    + time_cond="global": ein scale/shift-Paar statt eines je Position
    + Shape-Pruefung in forward, dim-Pruefung in SinusoidalPosEmb
    + esm_layers ist Pflicht statt Default None
    + Keyword-only (*,): in Torres' ddim_sample rutscht self_cond
      positionell in den Slot design_len von model_predictions
    - classes, self_condition, x_self_cond: nie benutzt bzw. in
      generate.py auf False gesetzt
    - if exists(t): steht hinter t = self.time_mlp(t), also immer True
    - layer_idx, attn: Schleifenvariablen werden nie gelesen
    - r = x.clone(): kein In-place zwischen Zuweisung und Nutzung
    - device = x.device: nie benutzt
    - time_dim: bei Torres schon = embed_dim, damit ueberfluessig
"""


# === 0 Importe ===

# Extern:
import math
import copy

import torch
import torch.nn as nn

from esm.modules import ESM1bLayerNorm

# Aus Projekt:
from aguirre.config import Config


# === 1 Das Netz ===

class SinusoidalPosEmb(nn.Module):
    """Zeitschritt t -> (B, dim) Fourier-Features.

    Der Skalar t wird auf dim/2 Frequenzen abgebildet und als
    sin/cos-Paar ausgegeben. Ohne das bekaeme das MLP eine einzelne Zahl
    zwischen 0 und T und muesste die Aufloesung selbst lernen.

    Args:
        dim: Ausgabedimension, muss gerade sein (1/2 sinus,
        1/2 cosinus).
    """

    def __init__(self, dim: int):
        super().__init__()
        # Volle dim noetig, sonst faellt die halbe Dimension weg.
        if dim % 2 != 0:
            raise ValueError(f"dim muss gerade sein, ist {dim}")
        self.dim = dim

    def forward(self, t: torch.Tensor):
        """(B,) long Zeitschritt -> (B, dim) float."""
        
        half_dim = self.dim // 2
        freq = math.log(10000) / (half_dim - 1)
        freq = torch.exp(torch.arange(half_dim, device=t.device) * -freq)
        emb = t[:, None].float() * freq[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class DenoiseTransformer(nn.Module):
    """Schaetzt x_0 (bzw. eps oder v) aus x_t und t.

    Nimmt einfache Werte, kein Config-Objekt, build_denoiser() reicht
    die Config-Felder herein.

    Args:
        embed_dim: D. ESM2-8M: 320, ESM2-650M: 1280.
        pep_max_len: L, Sequenzlaenge in Residuen (CLS/EOS sind ab).
        esm_layers: nn.ModuleList vortrainierter ESM-2-TransformerLayer.
            Pflicht und trainierbar (siehe trainable_esm_layers()).
        time_cond: "per_position" (Torres) oder "global",
        siehe time_mlp.
    """

    def __init__(
            self,
            *,
            embed_dim: int,
            pep_max_len: int,
            esm_layers: nn.ModuleList,
            time_cond: str
    ):
        super().__init__()

        if time_cond not in {"per_position", "global"}:
            raise ValueError(
                f"unbekanntes time_cond {time_cond}, erlaubt 'per_position' "
                f"und 'global'")
        if esm_layers is None or len(esm_layers) == 0:
            raise ValueError("esm_layers fehlen! Denoiser wird zum reinen MLP")

        self.embed_dim = embed_dim
        self.pep_max_len = pep_max_len
        self.time_cond = time_cond

        # Torres gibt jeder Position ihr eigenes scale/shift-Paar. Die letzte
        # Linear-Schicht hat dadurch embed_dim * (embed_dim * L * 2) Gewichte:
        #   ESM2-8M,   D= 320, L=42  ->   8,6 Mio (94 % des eigenen Netzes)
        #   ESM2-650M, D=1280, L=50  -> 164,0 Mio (mit Adam ca. 2,6 GB VRAM)
        # "global" gibt stattdessen nur ein Paar aus und broadcastet es ueber L,
        # die uebliche FiLM-Form, bei D=1280 nur 3,3 Mio.
        if time_cond == "per_position":
            time_out = embed_dim * pep_max_len * 2
        else:
            time_out = embed_dim * 2

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, time_out)
        )

        #Eingangs_MLP
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim) 
        )

        #Vortrainiertes ESM-2-Attention
        self.esm_layers = esm_layers
        self.emb_layer_norm_after = ESM1bLayerNorm(embed_dim)

        #Ausgangs-MLP
        self.out_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            *,
            padding_mask: torch.Tensor
    ):
        """Ein Entrausch-Schritt.

        Args:
            x: (B, L, D) verrauschtes Embedding. t: (B,) Zeitschritt pro
            Batch-Element. padding_mask: (B, L) bool, True = Padding.
            Keyword-only und ohne
                Default; explizit None maskiert nichts.

        Returns:
            (B, L, D) Vorhersage, je nach objective aus diffusion.py:
            x_0, eps oder v.
        """

        B, L, D = x.shape
        if L != self.pep_max_len or D != self.embed_dim:
            raise ValueError(
                f"x hat shape {x.shape}, erwartet (B, {self.pep_max_len}, "
                f"{self.embed_dim}). "
                f"Check, ob die cfg.pep_max_len und cfg.embed_dim zu den "
                f"ESMWrapper Embeddings passen?"
            )
        if padding_mask is not None and (padding_mask.shape) !=(B, L):
            raise ValueError(
                f"padding_mask hat Shape {padding_mask.shape}, erwartet "
                f"{(B, L)}."
            )

        #FiLM: scale und shift aus dem Zeitschritt 
        #(B, 2DL) oder (B, 2D)
        emb = self.time_mlp(t)
        if self.time_cond == "per_position":
            emb = emb.reshape(B, self.pep_max_len, 2 * self.embed_dim)    #(B, L, 2D)
        elif self.time_cond == "global":
            emb = emb.reshape(
    B, 1, 2 * self.embed_dim)                   #(B, 1, 2D) 
        else:
            raise ValueError(
                f"Eingegebene time_cond unbekannt {self.time_cond}, zulaessig "
                f"'per_position' und 'global'"
            )     
        #(B, L|1, D)
        scale, shift = emb.chunk(2, dim=-1)
        #(B, L, D)
        x = x * (scale + 1.0) + shift

        # Padding nullen: shift wird auch auf Padding-Positionen addiert
        # und q_sample hinterlaesst dort ohnehin Rauschen.
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1),
                              0.0)            #(B, L, D)

        #In ESM-Konvention (L, B, D) umwandeln padding_mask bleibt (B,L)
        #(L, B, D)
        x = x.transpose(0, 1)
        r = x
        #(L, B, D)
        x = self.mlp(x)

        #Attention.
        for layer in self.esm_layers:
            x, _ = layer(
    x, self_attn_padding_mask=padding_mask)          #(L, B, D)

        #Residual + LayerNorm
        #(L, B, D)
        x = x + r
        x = self.emb_layer_norm_after(
            x)                                  #(L, B, D)

        #Zurueck in urspruengliches shape (B, L, D)
        #(B, L, D)
        x = x.transpose(0, 1)
        #(B, L, D)
        return self.out_mlp(x)


# === 2 Aufbau ===

def trainable_esm_layers(esm_model, n_layers: int = None):
    """Eigene, trainierbare deepcopy der ESM-2-Attention-Layer.

    Der ESMWrapper setzt requires_grad_(False) auf sein Modell. Direkt
    hereingereicht waere der halbe Denoiser eingefroren, ohne
    Fehlermeldung, der Loss saenke nur kaum. Die Kopie trennt ausserdem
    die Gewichte: der Encoder muss eingefroren bleiben, sonst verschiebt
    sich waehrend des Trainings der Raum, in den diffundiert wird.

    Args:
        esm_model: geladenes ESM-2-Modell.
        n_layers: nur die ersten n Layer uebernehmen. None = alle.

    Returns:
        nn.ModuleList trainierbarer TransformerLayer.
    """

    layers = list(esm_model.layers)

    if n_layers is not None:
        if not 0 < n_layers <= len(layers):
            raise ValueError(
                f"n_esm_layers={n_layers}, Modell hat {len(layers)} Layer.")
        layers = layers[:n_layers]

    layers = nn.ModuleList(copy.deepcopy(layers))
    layers.requires_grad_(True)
    return layers


def build_denoiser(cfg: Config, esm_model):
    """Baut den DenoiseTransformer aus der Config.

    Nutzt das bereits geladene ESM des Wrappers, statt es ein zweites
    Mal zu laden.

    Args:
        cfg: gelesen werden embed_dim, pep_max_len, n_esm_layers,
        time_cond. esm_model: geladenes ESM-2-Modell aus dem ESMWrapper.

    Returns:
        DenoiseTransformer, bereit fuer DiffusionProcess(denoiser, cfg).
    """

    layers = trainable_esm_layers(esm_model, cfg.n_esm_layers)
     
    return DenoiseTransformer(
        embed_dim=cfg.embed_dim,
        pep_max_len=cfg.pep_max_len,
        esm_layers=layers,
        time_cond=cfg.time_cond
    )
 