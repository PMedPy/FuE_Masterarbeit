"""Abschnitt 4: Noise-Schedule und Diffusionsprozess.

Kennt die Mathematik, aber kein Netz-Innenleben: bekommt ein Modell
uebergeben und ruft es auf. Diese Grenze ist die wichtigste im Projekt,
dadurch wird ein Architektur-Experiment ein Einzeiler-Tausch. Dateien,
Checkpoints und Sequenzen liegen in sampler.py.

Rahmen: DDPM (Ho et al. 2020, arXiv:2006.11239), nicht score-based.
Sampling ist der ancestral sampler, keine Langevin-Dynamik. Objective im
Torres-Checkpoint: "pred_x0" (das Netz schaetzt x_0, nicht eps).

Abweichung Torres (gegen GaussianDiffusion1D in ampdiffusion.py):
    + loss_elements: elementweiser Fehler (B, L, D), Naht zum Trainer
    + reduce_loss + cfg.loss_reduction "none" (= Torres) | "token" |
      "sequence"; Reduktion von der Mathematik getrennt,
      ersetzt mask_loss
    + snr-Buffer und loss_weight(t): verallgemeinert p2_loss_weight,
      Schemata "none" (= Torres) | "p2" | "min_snr"
    + beta_schedules als dict statt if/elif-Kette im Konstruktor
    + check_shape() mit sprechender Meldung
    - log_one_minus_alphas_cumprod: Altlast, nie verwendet
    - self_condition, x_self_cond: in generate.py auf False
    - sampling_timesteps, is_ddim_sampling, ddim_sampling_eta: in
      generate.py nicht gesetzt, damit immer is_ddim_sampling = False
    - p2_loss_weight: gamma = 0, also ueberall exakt 1 -- ersetzt durch
      loss_weight(), weight=None reproduziert Torres
    - normalize, unnormalize, auto_normalize: auf False gestellt
    - predict_noise_from_start: nur fuer DDIM, und DDIM ist in Torres
      fehlerhaft (siehe denoiser.py)
    - ModelPrediction / Rueckgabe (eps, x_0): q_posterior braucht
    nur x_0
"""


# === 0 Importe ===

# Extern:
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm.auto import tqdm

# Aus Projekt:
from aguirre.config import Config


# === 1 Beta-Schedules ===

# beta_t ist die Varianz des Rauschens, das in einem Schritt dazukommt:
#     q(x_t | x_{t-1}) = N(x_t ; sqrt(1 - beta_t) * x_{t-1}, beta_t * I)
# Der Schedule legt fest, wie schnell Information zerstoert werden, alles
# andere folgt daraus.
#
# Beide Funktionen rechnen in float64 und werden erst beim Registrieren
# als Buffer auf float32 gecastet: alphas_cumprod ist ein Produkt ueber
# 1000 Faktoren < 1 und laeuft gegen ~1e-9, in float32 akkumuliert das
# sichtbaren Rundungsfehler.
def linear_beta_schedule(timesteps):
    """Linearer Schedule aus Ho et al. (2020). Im Projekt nicht benutzt.

    Vorgehalten fuer einen Vergleichslauf gegen "cosine".
    """
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)

def cosine_beta_schedule(timesteps, s=0.008):
    """Kosinus-Schedule aus Nichol & Dhariwal (2021).

    Definiert nicht beta, sondern direkt alpha_bar:

        alpha_bar(t) = cos( ((t/T + s) / (1 + s)) * pi/2 )^2

    normiert auf alpha_bar(0) = 1; die betas folgen aus beta_t = 1 -
    alpha_bar(t) / alpha_bar(t-1). s = 0.008 verhindert, dass beta_1
    exakt 0 wird, sonst Division durch 0 in den abgeleiteten Groessen.
    """
    steps = timesteps +1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(
        ((x / timesteps) + s) / (1 + s) * math.pi * 0.5) **2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0, 0.999)


beta_schedules = {
    "linear": linear_beta_schedule,
    "cosine": cosine_beta_schedule
}


# === 2 Noise-Schedule ===

class NoiseSchedule(nn.Module):
    """betas, alphas, alpha_bar und abgeleitete Groessen als Buffer.

    Haelt nur Konstanten -- keine Parameter, kein forward().
    register_buffer sorgt dafuer, dass sie mit .to(device) wandern und
    im state_dict landen.

    Args:
        timesteps: Anzahl Diffusionsschritte T.
        beta_schedule: Schluessel aus beta_schedules.
    """
    def __init__(self, timesteps: int, beta_schedule: str):
        super().__init__()

        if beta_schedule not in beta_schedules:
            raise ValueError(
                f"unbekannter beta_schedule {beta_schedule},"
                f"erlaubt: {sorted(beta_schedules)}"
            )

        # Durch Dictionary muss die Funktion vorher aus beta_schedule
        # rausgenommen und gestartet werden
        betas = beta_schedules[beta_schedule](timesteps)
        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)

        # Grundgroessen
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        snr = alphas_cumprod / (1.0 - alphas_cumprod).clamp(min= 1e-8)

        # Torres nutzt lambda -> durch Funktion ersetzt fur
        # bessere Uebersicht
        def reg(name: str, val: torch.Tensor):
            self.register_buffer(name, val.to(torch.float32))

        reg("betas", betas)
        reg("alphas", alphas)
        reg("alphas_cumprod", alphas_cumprod)
        reg("alphas_cumprod_prev", alphas_cumprod_prev)
        reg("snr", snr.clamp(max=1e4)) # Clamp gegen numerische Instabilitaet

        # fuer q(x_t | x_0) also q_sample
        reg("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        reg("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        # Umrechnung zwischen x_0-, eps- und v-Parametrisierung fuer im
        # Training objective='pred_v' -> genutzt wird aber pred_x_0
        reg("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        reg("sqrt_recipm1_alphas_cumprod",
     torch.sqrt(1.0 / alphas_cumprod - 1.0))

        # fuer die Posterior q(x_{t-1} | x_t, x_0), genutzt
        # in q_posterior()
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        reg("posterior_variance", posterior_variance)
        reg("posterior_log_variance_clipped",
     torch.log(posterior_variance.clamp(min=1e-20)))
        reg("posterior_mean_coef1", betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        reg("posterior_mean_coef2", (1.0 - alphas_cumprod_prev)
            * torch.sqrt(alphas) / (1.0 - alphas_cumprod))

    @staticmethod
    def extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size):
        """a[t] herausgreifen und auf (B, 1, 1) umformen.

        Args:
            a: Buffer der Laenge T, z.B. sqrt_alphas_cumprod.
            t: (B,) long, Zeitschritt pro Batch-Element.
            x_shape: Shape des Tensors, auf den gebroadcastet wird.

        Returns:
            (B, 1, 1) broadcastet ueber L und D, jedes Batch-Element
            bekommt seinen eigenen Skalar.
        """
        
        b = t.shape[0]                                                
        #(B,); t auf das Device von a holen
        out = a.gather(-1, t.to(a.device))
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))        #(B, 1, 1)


# === 3 Diffusions-Prozess ===

class DiffusionProcess(nn.Module):
    """Forward-Rauschen, Trainings-Loss und Reverse-Pfad. Wrappt
    den Denoiser.

    Args:
        model: Denoiser mit Signatur model(x, t, padding_mask=...) ->
            (B, L, D). Darf None sein, wenn nur gerauscht wird.
        cfg: gelesen werden
            pep_max_len     -> L, Sequenzlaenge in Residuen
            embed_dim       -> D
            timesteps       -> T
            beta_schedule   -> "cosine" (Default) | "linear"
            objective       -> "pred_x0" | "pred_noise" | "pred_v"
            loss_type       -> "l1" | "l2"
            loss_reduction  -> "sequence" (Default) | "none" | "token"
            loss_weight_scheme, loss_weight_gamma, loss_weight_k,
            loss_weight_normalize  -> Gewichtung w(t), siehe loss_weight()
    """

    def __init__(self, model, cfg: Config):
        
        super().__init__()
        # Aufruf der Fehler, wenn etwas nicht stimmt schon hier statt
        # erst spaeter
        if cfg.objective not in {"pred_x0", "pred_noise", "pred_v"}:
            raise ValueError(f"unbekanntes objective {cfg.objective}")
        if cfg.loss_type not in {"l1", "l2"}:
            raise ValueError(f"unbekannter loss_type {cfg.loss_type}")
        if cfg.loss_reduction not in {"none", "token", "sequence"}:
            raise ValueError(f"unbekannte loss_reduction {cfg.loss_reduction}")
        if cfg.loss_weight_scheme not in {"none", "p2", "min_snr"}:
            raise ValueError(
                f"unbekanntes loss_weight_scheme {cfg.loss_weight_scheme}")

        self.model = model
        self.cfg = cfg
        self.pep_max_len = cfg.pep_max_len
        self.embed_dim = cfg.embed_dim
        self.objective = cfg.objective
        self.loss_type = cfg.loss_type
        self.loss_reduction = cfg.loss_reduction
        self.loss_weight_scheme = cfg.loss_weight_scheme
        self.loss_weight_gamma = cfg.loss_weight_gamma
        self.loss_weight_k = cfg.loss_weight_k
        self.loss_weight_normalize = cfg.loss_weight_normalize

        #Scheduler
        self.schedule = NoiseSchedule(
    timesteps=cfg.timesteps,
     beta_schedule=cfg.beta_schedule)
        self.num_timesteps = self.schedule.num_timesteps

    # --- Forward-Pfad ---
    def q_sample(
            self,
             x_start: torch.Tensor,
             t: torch.Tensor,
             noise = None,
    ):
        """Forward-Prozess: x_0 in einem Sprung auf Schritt t rauschen.

            q(x_t | x_0) = N( x_t ; sqrt(alpha_bar_t) * x_0, (1 -
            alpha_bar_t) * I )

        umgeschrieben mit dem Reparametrisierungstrick:

            x_t = sqrt(alpha_bar_t) * x_0  +  sqrt(1 - alpha_bar_t) * eps

        Args:
            x_start: x_0, ESM-Embedding.
            t: Zeitschritt pro Batch-Element.
            noise: eps. None -> frisch gezogen.

        Returns:
            x_t
        """

        self.check_shape(x_start)
        if noise is None:
            #(B, L, D) ersetzt default()/exists() aus ampdiffusion
            noise = torch.randn_like(x_start)

        extract = self.schedule.extract
        #Reine shape Zusatzzeile -> (B, 1, 1)
        sqrt_ab = extract(self.schedule.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_1map = extract(
    self.schedule.sqrt_one_minus_alphas_cumprod,
    t,
     x_start.shape)     #Reine shape Zusatzzeile -> (B, 1, 1)
        x_t = sqrt_ab * x_start + sqrt_1map * noise                                            #(B, L, D)
        
        #(B, L, D)
        return x_t

    # --- Parametrisierung ---
    def predict_v(
            self,
            x_start: torch.Tensor,
            t: torch.Tensor,
            noise: torch.Tensor
    ):
        """v-Parametrisierung (Salimans & Ho 2022, Appendix D).

            v = sqrt(alpha_bar) * eps - sqrt(1 - alpha_bar) * x_0

        Nur fuer objective='pred_v' gebraucht: dann ist v das Ziel, auf
        das der Denoiser regressiert.

        Args:
            x_start: (B, L, D)  x_0.
            t: Zeitschritt.
            noise: eps.

        Returns:
            v
        """

        extract = self.schedule.extract
        #Reine shape Zusatzzeile -> (B, 1, 1)
        sqrt_ab = extract(self.schedule.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_1mab = extract(
    self.schedule.sqrt_one_minus_alphas_cumprod,
    t,
     x_start.shape)      #Reine shape Zusatzzeile -> (B, 1, 1)
        return sqrt_ab * noise - sqrt_1mab * x_start                                            # (B, L, D)

    # Parametrisierungs-Umrechnung und Posterior (reine
    # Schedule-Methriken ohne Netzaufruf)
    def predict_start_from_noise(
            self,
            x_t: torch.Tensor,
            t: torch.Tensor,
            noise: torch.Tensor
    ):
        """x_0 aus x_t und eps zurueckrechnen -> Umkehr  von q_sample.

            x_0 = sqrt(1/alpha_bar) * x_t - sqrt(1/alpha_bar - 1) * eps

        Gebraucht nur fuer objective = "pred_noise".

        Args:
            x_t: (B, L, D) verrauschtes Embedding.
            t: (B,) Zeitschritt pro Batch-Element.
            noise: (B, L, D) eps.

        Returns:
            (B, L, D) x_0.
        """
        extract = self.schedule.extract
        return(
            extract(
    self.schedule.sqrt_recip_alphas_cumprod,
    t,
     x_t.shape) * x_t
            - extract(self.schedule.sqrt_recipm1_alphas_cumprod,
                      t, x_t.shape) * noise
        )                                                                                  #(B, L, D)

    def predict_start_from_v(
            self,
            x_t: torch.Tensor,
            t: torch.Tensor,
            v: torch.Tensor,
    ):
        """x_0 aus x_t und v zurueckrechnen -- Gegenstueck zu predict_v.

            x_0 = sqrt(alpha_bar) * x_t - sqrt(1 - alpha_bar) * v

        Gebraucht nur fuer objective='pred_v'.

        Args:
            x_t: (B, L, D) verrauschtes Embedding.
            t: (B,) Zeitschritt pro Batch-Element.
            v: (B, L, D) v-Vorhersage des Netzes.

        Returns:
            (B, L, D) x_0.
        """
        extract = self.schedule.extract
        return (
            extract(self.schedule.sqrt_alphas_cumprod, t, x_t.shape) * x_t
            - extract(self.schedule.sqrt_one_minus_alphas_cumprod,
                      t, x_t.shape) * v
        )                                                                               #(B, L, D)

    def q_posterior(
            self,
            x_start: torch.Tensor,
            x_t: torch.Tensor,
            t: torch.Tensor,
    ):
        """Mittelwert und Varianz von q(x_{t-1} | x_t, x_0).

            mu = coef1 * x_0 + coef2 * x_t

        Geschlossene Loesung des Reverse-Schritts bei bekanntem x_0,
        mit der Netz-Schaetzung wird daraus der ancestral Sampler

        Args:
            x_start: (B, L, D) geschaetztes x_0.
            x_t: (B, L, D) aktueller Zustand.
            t: (B,) Zeitschritt pro Batch-Element.

        Returns:
            (mean, var, log_var), alle (B, L, D). 'var' wird beim
            Sampling nicht gebraucht (p_sample nutzt log_var) ist aber
            fuer Diagnosen praktisch
        """
        extract = self.schedule.extract
        mean = (
            extract(self.schedule.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.schedule.posterior_mean_coef2, t, x_t.shape) * x_t
        )                                                                                  # (B, L, D)
        var = extract(self.schedule.posterior_variance, t,
                      x_t.shape)                      # (B, L, D)
        log_var = extract(
    self.schedule.posterior_log_variance_clipped,
    t,
     x_t.shape)
        return mean, var, log_var
                            
    # --- Loss ---
    @property
    def loss_fn(self):
        return F.l1_loss if self.loss_type == "l1" else F.mse_loss

    def check_shape(self, x: torch.Tensor):
        """Frueher Shape-Check mit sprechender Meldung.

        Bei Torres bricht p_losses bei falscher Shape erst in
        der Rechnung ab, ohne zu sagen woran es lag.

        Args:
            x: (B, L, D) zu pruefendes Embedding.

        Raises:
            ValueError: wenn ndim, L oder D nicht passen.
        """
        
        if x.ndim != 3 or x.shape[1] != self.pep_max_len or x.shape[2] != self.embed_dim:
            raise ValueError(
                f"Embedding hat Shape {tuple(x.shape)}, erwartet "
                f"(B, {self.pep_max_len}, {self.embed_dim}). "
                "Haeufigste Ursache: CLS/EOS wurden nicht abgeschnitten."
            )

    def loss_elements(
            self,
            x_start: torch.Tensor,
            t: torch.Tensor,
            padding_mask: torch.Tensor,
            noise = None,
    ):
        """Elementweiser Fehler (B, L, D), unreduziert.

        Naht zum Trainer: wer die Reduktion selbst steuern will, ruft
        diese Methode und reduce_loss() getrennt. Das Ziel haengt am
        objective: eps, x_0 oder v.

        Args:
            x_start: (B, L, D) x_0. t: (B,) long, Zeitschritt pro
            Batch-Element. padding_mask: (B, L) bool, True = Padding.
            Wird hier nur an den
                Denoiser gereicht, nicht auf den Loss angewandt.
            noise: (B, L, D) eps. None -> frisch gezogen.

        Returns:
            (B, L, D) elementweiser Fehler, dieselbe Shape wie x_start.
        """
        #Guardian
        if self.model is None:
                    # Absicherung, dass alles auch mit mehreren py Branches
                    # korrekt aufgerufen wurde.
                    raise RuntimeError(
                        "DiffusionProcess model nicht uebergeben")
        self.check_shape(x_start)
        if noise is None:
            noise = torch.randn_like(x_start)                        #(B, L, D)

        # Ziehen aus Zeit-Abhaengiger Verteilung
        x_t = self.q_sample(x_start, t, noise=noise)

        model_out = self.model(x_t, t, padding_mask=padding_mask)    #(B, L, D)

        if self.objective == "pred_noise":
            target = noise                                           #(B, L, D)
        elif self.objective == "pred_x0":
            target = x_start                                         #(B, L, D)
        elif self.objective == "pred_v":
            target = self.predict_v(x_start, t, noise)               #(B, L, D)
        else: 
            raise ValueError(
                f"Es gibt kein Objective '{self.objective}', ein zulaessiges "
                f"Objektive waehlen:\n"
                "pred_noise\n"
                "pred_x0\n"
                "pred_v"
            )
        
        #Ausgabe mit Guardian:
        loss = self.loss_fn(model_out, target, reduction="none")
        if loss.shape != x_start.shape:
            raise ValueError(
                            f"Loss hat falsche Shapes. Erwartet: "
                            f"{x_start.shape}, Tatsaechlich: {loss.shape}"
                            "Der Denoiser gibt einen anderen Shape zurueck "
                            "als er bekommt. loss_fn =/= x_start"
                        )
        return loss #(B, L, D)

    def loss_weight(self, t:torch.Tensor):
        """Gewichte w(t) pro Batch-Element fuer die Loss-Gewichtung
        ueber t.

        Torres verallgemeinert dessen p2_loss_weight. Schemata ueber
        cfg.loss_weight_scheme "none" (= Torres), "p2" (Choi et al.
        2022), "min_snr" (Hang et al. 2023).

        Args:
            t: (B,) long, Zeitschritt pro Batch-Element.

        Returns:
            (B,) Gewichte, oder None bei Schema "none" -- dann greift
            der `if weight is not None`-Zweig in reduce_loss() nicht.
        """
        
        
        if self.loss_weight_scheme == "none":
            return None
        
        snr = self.schedule.extract(self.schedule.snr, t, t.shape)   # (B,)

        if self.loss_weight_scheme == "p2":
            w = 1 / (self.loss_weight_k + snr )**self.loss_weight_gamma
            return w
        if self.loss_weight_scheme == "min_snr":
            capped = snr.clamp(max = self.loss_weight_gamma)
            if self.objective == "pred_x0":
                w = capped

            elif self.objective == "pred_noise":
                num = capped
                denom = snr
                w = num / denom

            elif self.objective == "pred_v":
                num = capped
                denom = snr + 1.0
                w = num / denom
            
            else: 
                raise ValueError(f"unbekanntes objektive {self.objective}")
            
        else: 
            raise ValueError(
                f"unbekanntes loss_weight_scheme {self.loss_weight_scheme}"
            )
        return w
          
                      
    def reduce_loss(
            self,
            loss_el: torch.Tensor,
            padding_mask: torch.Tensor,
            *,
            weight: torch.Tensor | None = None,
            mode: str | None = None,
    ):
        """Elementweisen Fehler zu einem Skalar mitteln.

        Alle Modi sind gewichtete Mittel UEBER SEQUENZEN und
        unterscheiden sich nur im Gewicht omega_b:
            "none"      omega_b = 1/B, ohne Maske (reproduziert Torres)
            "sequence"  omega_b = 1/B, maskiert   -> jede Sequenz zaehlt gleich
            "token"     omega_b = L_b / sum(L)    -> jedes Residuum zaehlt gleich

        Torres mittelt ueber alle Positionen, also auch ueber Padding,
        wo das Ziel konstant 0 ist. Das verduennt das
        Gradientensignal proportional zum Padding-Anteil: gemessen 1,33
        gegen 0,72 bei durchschnittlich halb gefuellten Sequenzen.

        Args:
            loss_el: (B, L, D) elementweiser Fehler aus loss_elements().
            padding_mask: (B, L) bool, True = Padding. weight: (B,)
            optionale Zusatzgewichtung pro Batch-Element, z.B.
                w(t) aus loss_weight(). None = aus.
            mode: ueberschreibt cfg.loss_reduction. None =
            Config benutzen.

        Returns:
            () Skalar.
        """
        #Guardian
        mode = self.loss_reduction if mode is None else mode
        if mode not in {"none", "token", "sequence"}:
            raise ValueError(
                f"unbekannter mode {mode!r}, erlaubt: 'none', 'token', "
                f"'sequence'"
            )
        if loss_el.ndim != 3 or loss_el.shape[:2] != padding_mask.shape:
            raise ValueError(
                f"loss_el hat Shape {tuple(loss_el.shape)}, padding_mask "
                f"{tuple(padding_mask.shape)}. Erwartet (B, L, D) und (B, L)."
            )
    
        B, L, D = loss_el.shape
        keep = (~padding_mask).unsqueeze(-1).to(loss_el.dtype)        # (B, L, 1)
        # (B,)  = L_b
        valid_b = keep.sum(dim=(1, 2))

        if mode == "none":
            per_seq = loss_el.flatten(start_dim=1).mean(dim=1)        # (B,)
            omega = loss_el.new_full((B,), 1.0 / B)                   # (B,)
        else:
            denom = (valid_b * D).clamp(min=1.0)                      # (B,)
            per_seq = (loss_el * keep).sum(dim=(1, 2)) / denom        # (B,)
            if mode == "sequence":
                omega = loss_el.new_full((B,), 1.0 / B)               # (B,)
            else:                                                     # "token"
                omega = valid_b / valid_b.sum().clamp(min=1.0)        # (B,)

        if weight is not None:
            if weight.shape != (B,):
                raise ValueError(
                    f"weight hat Shape {tuple(weight.shape)}, erwartet ({B},)."
                )
            omega = omega * weight.to(dtype=omega.dtype, device=omega.device)
            if self.loss_weight_normalize:
                omega = omega / omega.sum().clamp(min=1e-12)              # neu normieren

        return (per_seq * omega).sum()                                # ()
            
    def p_losses(
            self,
            x_start: torch.Tensor,
            t: torch.Tensor,
            padding_mask: torch.Tensor,
            noise=None,
            *,
            weight: torch.Tensor | None = None,
            mode: str | None = None,
    ) -> torch.Tensor:
        """Ein Trainingsschritt: rauschen, vorhersagen
        lassen, vergleichen.

        Komposition aus loss_elements() und reduce_loss(); Shapes und
        Semantik der Argumente dort.

        Args:
            x_start: (B, L, D) x_0. t: (B,) long, Zeitschritt pro
            Batch-Element. padding_mask: (B, L) bool, True = Padding.
            noise: (B, L, D) eps. None -> frisch gezogen. weight: (B,)
            w(t) oder None. mode: ueberschreibt cfg.loss_reduction. None
            = Config benutzen.

        Returns:
            () Skalar-Loss.
        """
        loss_el = self.loss_elements(
    x_start, t, padding_mask, noise=noise)   # (B, L, D)
        return self.reduce_loss(loss_el, padding_mask,
                                weight=weight, mode=mode)
    

    def forward(
        self,
        x_start: torch.Tensor,
        padding_mask: torch.Tensor,
        noise = None,
        mode: str | None = None,
    ):
        """Trainings-Entry-Point: t ziehen, Loss rechnen.

        Args:
            x_start: (B, L, D) rohe ESM-Embeddings. padding_mask: (B, L)
            bool, True = Padding. noise: (B, L, D) eps. None -> frisch
            gezogen. mode: ueberschreibt cfg.loss_reduction. None =
            Config benutzen.

        Returns:
            () Skalar-Loss. Das Gewicht w(t) wird hier aus
            loss_weight(t) geholt und an p_losses durchgereicht.
        """

        b = x_start.shape[0]
        t = torch.randint(0, self.num_timesteps, (b,),
                          device=x_start.device).long()    #(B,)

        return self.p_losses(x_start, t, padding_mask=padding_mask,
                             noise=noise, weight= self.loss_weight(t), mode = mode)        #()


    # --- Reverse-Pfad ---
    def model_predictions(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            padding_mask: torch.Tensor,
    ):
        """Netz rufen und die Ausgabe auf x_0 normalisieren.

        Einzige Stelle, an der objective den Reverse-Pfad beruehrt,
        alles darunter rechnet nur noch mit x_0.

        Torres gibt nur x_0 zurueck statt (eps, x_0), weil kein DDIM
        benutzt wird. Kein Clipping. Torres ruft durchgaengig mit
        clip_x_start=False, und ESM-Embeddings liegen nicht in [-1, 1]
        -- clamp(-1, 1) wuerde das Signal zerstoeren.

        Args:
            x: (B, L, D) x_t.
            t: (B,) long, Zeitschritt pro Batch-Element.
            padding_mask: (B, L) bool, True = Padding.

        Returns:
            (B, L, D) x_0-Schaetzung.
        """
        if self.model is None:
            raise RuntimeError("DiffusionProcess model nicht uebergeben")

        model_out = self.model(
    x, t, padding_mask=padding_mask)                #(B, L, D)

        if self.objective == "pred_x0":
            #(B, L, D)
            x_start = model_out
        elif self.objective == "pred_noise":
            x_start = self.predict_start_from_noise(
                x, t, model_out)           #(B, L, D)
        elif self.objective == "pred_v":
            x_start = self.predict_start_from_v(
    x, t, model_out)               #(B, L, D)
        else:
            raise ValueError(f"unbekanntes objective {self.objective}")

        #(B, L, D)
        return x_start

    @torch.no_grad()
    def p_sample(
        self,
        x: torch.Tensor,
        t: int,
        padding_mask: torch.Tensor
    ):
        """Ein Reverse-Schritt: x_t -> x_{t-1}.

            x_{t-1} = mu_theta(x_t, t) + sigma_t * z,   z ~ N(0, I)

        Bei t = 0 kein Rauschen mehr, sonst waere das Ergebnis x_0
        + Rauschen.

        Args:
            x: (B, L, D) x_t.
            t: int, derselbe Schritt fuer den ganzen Batch.
            padding_mask: (B, L) bool, True = Padding.

        Returns:
            (x_prev, x_start), beide (B, L, D). x_start ist die aktuelle
            x_0-Schaetzung -- nuetzlich, um dem Sampler beim
            Konvergieren zuzusehen.
        """
        b = x.shape[0]
        batched_t = torch.full((b,), t, device = x.device, dtype=torch.long)

        x_start = self.model_predictions(x, batched_t, padding_mask)
        mean, _, log_var = self.q_posterior(x_start, x, batched_t)

        noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        x_prev = mean + (0.5 * log_var).exp() * noise
        return x_prev, x_start

    @torch.no_grad()
    def sample(
        self,
        padding_mask: torch.Tensor,
        *,
        zero_padding: bool = True,
        progress: bool = True
    ):
        """Ganze Reverse-Kette: x_T ~ N(0, I) bis x_0.

        B und L kommen aus padding_mask, D aus der Config, deshalb kein
        eigenes shape-Argument. Rueckgabe liegt im Trainingsraum: war
        der standardisiert, muss sampler.py zurueckrechnen, bevor der
        lm_head drankommt.

        Args:
            x_T wird hier gezogen. padding_mask: (B, L) bool, True =
            Padding. Aus helpers.masker(). zero_padding:
            Padding-Positionen nach jedem Schritt auf 0 setzen.
                Der Denoiser nullt sie intern, p_sample addiert danach
                wieder Rauschen. Fuers Ergebnis irrelevant (wird
                abgeschnitten), haelt aber x_t interpretierbar.
            progress: tqdm-Fortschrittsbalken ueber die T Schritte.

        Returns:
            (B, L, D) x_0, nicht dekodiert und nicht zurueckgerechnet.
        """
        if padding_mask.ndim != 2:
            raise ValueError(
                f"padding_mask hat Shape {padding_mask.shape}, erwartet (B, "
                f"L)")
        if padding_mask.dtype != torch.bool:
            raise ValueError(
                f"padding_mask hat dtype {padding_mask.dtype}, erwartet "
                f"torch.bool")
        B, L = padding_mask.shape
        if L != self.pep_max_len:
            raise ValueError(
                f"padding_mask hat L={L}, Config sagt "
                f"pep_max_len={self.pep_max_len}")
        if bool(padding_mask.all(dim=1).any()):
            raise ValueError(
                "Mindestens eine Sequenz ist vollstaendig maskiert (Laenge 0)")

        device = self.schedule.betas.device
        padding_mask = padding_mask.to(device)
        keep = (~padding_mask).unsqueeze(-1)

        was_training = self.training
        self.eval()
        try:
            x = torch.randn(B, L, self.embed_dim, device=device)
            if zero_padding:
                x = x * keep

            steps = reversed(range(0, self.num_timesteps))
            if progress:
                steps = tqdm(steps, total=self.num_timesteps, desc="sampling")

            for t in steps:
                x, _ = self.p_sample(x, t, padding_mask)
                if zero_padding:
                    x = x * keep   

        finally:
            self.train(was_training)

        return x
