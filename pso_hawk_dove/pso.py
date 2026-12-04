# -*- coding: utf-8 -*-
"""
Module ALGORITHME DE BASE : PSO (topologie gbest).

Un seul moteur vectorisé NumPy sert à toutes les variantes. Les variantes ne diffèrent que
par deux « crochets » :
    particle_params(t, T, rng, problem) -> (w, c1, c2, sigma)   paramètres par particule
    after_iteration(info)                                       adaptation en fin d'itération
Le PSO standard utilise des paramètres constants ; le PSO-HD (hd_pso.py) surcharge ces crochets.

Continu : x <- x + v (bornes : écrêtage + vitesse annulée).
Binaire : x_j = 1 avec probabilité sigmoïde(v_j) (Kennedy & Eberhart, 1997).

Équité des comparaisons : pour une graine donnée, l'essaim INITIAL est identique pour tous
les algorithmes (graine d'initialisation séparée de celle de la dynamique).
"""

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Result:
    best_f: float
    best_x: np.ndarray
    history: np.ndarray            # meilleure valeur trouvée après chaque itération (indice 0 = init)
    evals: int
    evals_to_target: float         # nb d'évaluations pour atteindre le seuil (nan si jamais)
    time: float
    extras: dict = field(default_factory=dict)   # grandeurs propres à l'algorithme (jeu, etc.)


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


class PSO:
    name = "PSO-std"

    def __init__(self, n_particles=30, w=0.7298, c1=1.49618, c2=1.49618, w_end=None, name=None):
        """w, c1, c2 : constantes de constriction de Clerc (0.7298, 1.49618).
        w_end : si fourni, l'inertie décroît linéairement de w à w_end (variante LDW)."""
        self.n = n_particles
        self.w, self.c1, self.c2, self.w_end = w, c1, c2, w_end
        if name:
            self.name = name

    # ---- crochets à surcharger -------------------------------------------------
    def begin_run(self, problem):
        pass

    def particle_params(self, t, T, rng, problem):
        w = self.w if self.w_end is None else self.w + (self.w_end - self.w) * t / T
        return w, self.c1, self.c2, 0.0

    def after_iteration(self, info):
        pass

    def trace(self):
        return {}

    # ---- utilitaires -------------------------------------------------------------
    @staticmethod
    def _diversity(X):
        """Distance moyenne au barycentre de l'essaim."""
        return float(np.mean(np.linalg.norm(X - X.mean(axis=0), axis=1)))

    # ---- boucle principale -------------------------------------------------------
    def run(self, problem, seed):
        t0 = time.perf_counter()
        n, d = self.n, problem.dim
        init_rng = np.random.default_rng(seed)               # même essaim initial pour tous
        rng = np.random.default_rng(seed + 1_000_003)        # dynamique propre à l'algorithme
        vmax = problem.vmax
        self.begin_run(problem)

        X = problem.repair(problem.random_positions(init_rng, n))
        V = init_rng.uniform(-0.1 * vmax, 0.1 * vmax, size=(n, d))
        F = problem.evaluate(X)
        pbest, pF = X.copy(), F.copy()
        gi = int(np.argmin(pF))
        gbest, gF = pbest[gi].copy(), float(pF[gi])

        T = (problem.max_evals - n) // n            # nombre d'itérations (budget identique pour tous)
        history = np.empty(T + 1)
        history[0] = gF
        evals = n
        evals_to_target = evals if gF <= problem.target else np.nan
        D0 = max(self._diversity(X), 1e-12)

        for t in range(1, T + 1):
            w, c1, c2, sigma = self.particle_params(t, T, rng, problem)
            r1, r2 = rng.random((n, d)), rng.random((n, d))
            V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
            if np.any(np.asarray(sigma) > 0):
                V = V + rng.standard_normal((n, d)) * sigma
            V = np.clip(V, -vmax, vmax)

            if problem.binary:
                X = (rng.random((n, d)) < _sigmoid(V)).astype(float)
            else:
                X = X + V
                low, high = X < problem.lb, X > problem.ub
                X = np.clip(X, problem.lb, problem.ub)
                V = np.where(low | high, 0.0, V)
            X = problem.repair(X)

            F = problem.evaluate(X)
            evals += n
            improved = F < pF
            pbest[improved], pF[improved] = X[improved], F[improved]
            gi = int(np.argmin(pF))
            if pF[gi] < gF:
                gF, gbest = float(pF[gi]), pbest[gi].copy()
            history[t] = gF
            if np.isnan(evals_to_target) and gF <= problem.target:
                evals_to_target = evals

            self.after_iteration({
                "t": t, "T": T,
                "improved_frac": float(np.mean(improved)),
                "diversity_rel": min(1.0, self._diversity(X) / D0),
            })

        return Result(best_f=gF, best_x=gbest, history=history, evals=evals,
                      evals_to_target=evals_to_target, time=time.perf_counter() - t0,
                      extras=self.trace())
