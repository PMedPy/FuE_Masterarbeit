"""shuffle: Permutationstest um einen PPL-Scorer: Komposition bleibt,
Ordnung faellt.

R(s) = PPL_shuf / PPL_orig = exp(dL). Shuffling haelt Komposition,
Laenge und Nettoladung exakt konstant und zerstoert nur die Ordnung.
Jede Sequenz ist also ihre eigene gepaarte Kontrolle. Lesart der
Ausgabe: R ~ 1 natuerlich nur wegen der Zusammensetzung, R >> 1 echte
Ordnungsinformation, R < 1 die echte Reihenfolge ist unwahrscheinlicher
als eine zufaellige.

Umhuellt wird ProGen2, nicht ESM, bei ESM kuerzt der Quotient genau die
ordnungsbezogene Modellvorliebe nicht weg, die der Generator im
Latentraum optimiert hat.

ProGen2 ist dabei jedoch kausal und das BOS-Token konditioniert Position
1 stark auf M. Eine Permutation aendert also auch, welches Residuum am
N-Terminus steht. dL mischt internes Motiv und N-Terminus. R ist damit
kein reines Mass fuer internes Muster.
"""


from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Sequence

import numpy as np
import pandas as pd

from aguirre.evaluation import Scorer


def n_distinct_permutations(seq: str) -> int:
    """Zahl unterscheidbarer Permutationen von seq, exakt: N!
    / prod(n_a!).

    Setzt flag_lowcomplex: KKKWKKKK hat nur 8 davon, R ~ 1 ist dort
    konstruktionsbedingt. Ganzzahlig gerechnet, weil N! ab N ~ 20 die
    double-Genauigkeit verlaesst.
    """
    teiler = 1
    for n_a in Counter(seq).values():
        teiler *= math.factorial(n_a)
    return math.factorial(len(seq)) // teiler


class ShuffleScorer(Scorer):
    """Dekorator: umhuellt einen PPL-Scorer, liefert R, logR, p, sd.

    Berechnet selbst keine PPL! Laueft dadurch ohne eine Zeile
    Mehrarbeit ueber ProGen2Scorer und ESMPseudoPerplexityScorer. Der
    Cache-Fingerprint komponiert sich korrekt mit.

    Args:
        inner: Scorer, der ppl_column liefert (z.B. ProGen2Scorer()).
        ppl_column: Name der PPL-Spalte in inner.columns. n_perm: Zahl
        der Permutationen pro Sequenz. 50 dabei als Kompromiss:
            unter 20 wird z zu verrauscht. Bei n_perm = 1 ist sd per
            Definition (ddof=1) undefiniert. Dann sind sowohl sd, als
            auch z "NaN".
        seed: fuer Reproduzierbarkeit min_distinct: Schwelle fuer
        flag_lowcomplex. Default 12500 = K^2/0,2 fuer K=50,
            also < 0,1 erwartete Dubletten unter den gezogenen
            Permutationen. Skaliert mit n_perm^2. Bei anderem n_perm
            mitziehen, sonst ist sd zu klein!
    """

    name = "shuffle"
    columns = [
        "R_shuffle",
        "logR_shuffle",
        "p_shuffle",
        "sd_shuffle",
        "flag_lowcomplex",
    ]

    # z_shuffle ist bewusst keine Spalte. Evaluator._score_missing
    # verwirft jede Zeile mit NaN, und z ist bei sd = 0 undefiniert.
    # Eine solche Zeile verlor dadurch auch ihre voelig gueltigen Werte
    # R = 1, logR = 0, p = 1 und flag = True, und kam in der
    # Filterkaskade als komplett leere Zeile an.
    #
    # Ohne z enthaelt eine Zeile nur noch dann ein NaN, wenn der
    # innere Scorer die Sequenz wirklich nicht bewerten konnte und nur
    # dann soll diese verworfen und beim naechsten Lauf erneut
    # versucht werden.

    # Sollte z gebraucht werden kann es als Funktion zweier anderer Spalten erhalten werden:
    #     z = logR_shuffle / sd_shuffle

    def __init__(
        self,
        inner: Scorer,
        ppl_column: str,
        n_perm: int = 50,
        seed: int = 0,
        min_distinct: int = 12_500,
    ) -> None:
        if ppl_column not in inner.columns:
            raise ValueError(
                f"{ppl_column!r} nicht in inner.columns ({inner.columns})."
            )
        self.inner = inner
        self.ppl_column = ppl_column
        self.n_perm = n_perm
        self.seed = seed
        self.min_distinct = min_distinct

    @property
    def fingerprint(self) -> str:
        return (
            f"shuffle-{self.inner.fingerprint}-{self.ppl_column}"
            f"-K{self.n_perm}-s{self.seed}"
        )

    def score(self, sequences: Sequence[str]) -> pd.DataFrame:
        """Permutationstest je Sequenz: R = exp(mean_k L(pi_k) - L(s)).

        Verhaelt sich wie Scorer.score in evaluation.py. Abweichend ist
        jedoch flag_lowcomplex, welcher reine Zeichenstatistik und auch
        in einer NaN-Zeile gueltig ist.

        Entartete Sequenzen (nur eine unterscheidbare Permutation)
        werden analytisch belegt (R=1, sd=0, p=1) statt an inner gegeben
        -> Identische Zahlen, spart K+1 Forward-Passes je Sequenz.

        Kosten: (n_perm + 1) Forward-Passes je nicht entarteter Sequenz.
        """

        seqs = list(sequences)
        n = len(seqs)
        K = self.n_perm

        # Einmal rechnen, zweimal benutzen: fuer das Flag ganz unten und
        # fuer das Ueberspringen der entarteten Sequenzen. Ganzzahlig,
        # weil N! bei N = 50 jenseits der double-Genauigkeit liegt.
        n_distinct = [n_distinct_permutations(s) for s in seqs]
        entartet = np.array([d == 1 for d in n_distinct])          # (n,) bool

        # Permutationen nur fuer die nicht entarteten. Seed aus
        # sha1(sequence) + self.seed, bewusst NICHT aus dem Listenindex:
        # der Evaluator dedupliziert und uebergibt Bloecke von
        # flush_every Sequenzen, die Position einer Sequenz ist also
        # nicht stabil. So ist die Permutationsmenge eine Funktion der
        # Sequenz allein reihenfolgeunabhaengig und damit cachefest.
        aktiv = [s for s, e in zip(seqs, entartet) if not e]        # m Strings
        m = len(aktiv)
        perms: list[str] = []                                       # m * K
        for seq in aktiv:
            h = int(hashlib.sha1(seq.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(h + self.seed)
            reste = list(seq)
            for _ in range(K):
                perms.append("".join(rng.permutation(reste)))

        # Vorbelegt mit den analytischen Werten der entarteten
        # Sequenzen. Die aktiven Positionen werden unten ueberschrieben.
        R = np.ones(n)
        logR = np.zeros(n)
        sd = np.zeros(n)
        p = np.ones(n)

        if m:
            # Ein Aufruf fuer Originale und Permutationen. Layout der
            # Eingabe: [orig_0 .. orig_{m-1}, perm_0_0 .. perm_0_{K-1},
            # perm_1_0, ...]. Die Permutationen liegen sequenzweise
            # hintereinander, deshalb rekonstruiert ein einzelnes
            # reshape(m, K) die Zuordnung.
            ppl = self.inner.score(aktiv +
     perms)[self.ppl_column].to_numpy(float)
            # (m + m*K,)
            L = np.log(ppl)
            L_orig = L[:m]                                          # (m,)
            L_perm = L[m:].reshape(m, K)                            # (m, K)

            # Ueber die Permutationen das LOG mitteln, nicht die PPL:
            # Mitteln auf der PPL-Skala ueberschaetzt dL wegen Jensen.
            dL = L_perm.mean(axis=1) - L_orig                       # (m,)
            sd_aktiv = L_perm.std(axis=1, ddof=1)                   # (m,)

            # "<=" ist konservativ gewaehlt. Sollte ein Shuffle
            # zufaellig das Original ziehen, zaehlt es als Treffer,
            # statt nachgezogen zu werden. L_orig[:, None] -> (m, 1)
            # wird gegen (m, K) gebroadcastet, die Summe entlang axis=1
            # zaehlt jede Sequenz. +1 in Zaehler und Nenner verhindert p
            # = 0 und damit eine unendliche Evidenz.
            p_aktiv = (1 + (L_perm <= L_orig[:, None]).sum(axis=1)) / (K + 1)

            # Ohne diese Maske waere p bei nicht bewertbaren Sequenzen
            # 1/(K+1): NaN <= NaN ist False, es wuerde also "keine
            # Permutation war besser" gezaehlt und die Sequenz saehe
            # maximal signifikant aus. R, logR und sd sind durch die
            # NaN-Arithmetik schon NaN.
            unbewertbar = np.isnan(L_orig) | np.isnan(L_perm).any(axis=1)
            p_aktiv = np.where(unbewertbar, np.nan, p_aktiv)

            idx = np.flatnonzero(~entartet)                         # (m,)
            logR[idx] = dL
            R[idx] = np.exp(dL)
            sd[idx] = sd_aktiv
            p[idx] = p_aktiv

        werte = pd.DataFrame(
            {
                "R_shuffle": R,
                "logR_shuffle": logR,
                "p_shuffle": p,
                "sd_shuffle": sd,
                # Reine Zeichenstatistik, braucht kein Modell,
                # deshalb auch fuer nicht bewertbare Sequenzen
                # gueltig und nie NaN.
                "flag_lowcomplex": np.array(
                    [d < self.min_distinct for d in n_distinct]
                ),
            }
        )
        # Der Evaluator prueft die Spaltenreihenfolge streng
        # gegen columns.
        return werte[self.columns]
