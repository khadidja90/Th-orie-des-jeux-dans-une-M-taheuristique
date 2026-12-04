# -*- coding: utf-8 -*-
"""
Module PROBLÈMES.

Deux familles :
  1. Fonctions continues de benchmark (Sphere, Rastrigin, Rosenbrock, Ackley), minimisation.
  2. Sac à dos 0/1 (instances générées avec graine fixe, optimum exact par programmation dynamique).

Interface commune (minimisation) :
    problem.evaluate(X)          X : (n, d) -> f : (n,)
    problem.repair(X)            réparation éventuelle (identité par défaut)
    problem.random_positions(rng, n)
    problem.target               seuil de succès : succès si f <= target
    problem.max_evals            budget d'évaluations
"""

import numpy as np


class Problem:
    family = ""
    name = "problem"
    dim = 0
    binary = False
    lb = 0.0
    ub = 1.0
    optimum = None          # valeur optimale connue (de f, à minimiser)
    target = None           # seuil de succès
    max_evals = 10000

    @property
    def span(self):
        """Amplitude de l'espace de recherche (sert à échelonner vitesses et bruit)."""
        return float(self.ub - self.lb)

    @property
    def vmax(self):
        return 0.2 * self.span

    def random_positions(self, rng, n):
        return rng.uniform(self.lb, self.ub, size=(n, self.dim))

    def repair(self, X):
        return X

    def evaluate(self, X):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Famille 1 : fonctions continues
# ---------------------------------------------------------------------------
def _sphere(X):
    return np.sum(X ** 2, axis=1)


def _rastrigin(X):
    d = X.shape[1]
    return 10.0 * d + np.sum(X ** 2 - 10.0 * np.cos(2.0 * np.pi * X), axis=1)


def _rosenbrock(X):
    return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1.0 - X[:, :-1]) ** 2, axis=1)


def _ackley(X):
    d = X.shape[1]
    s1 = np.sqrt(np.sum(X ** 2, axis=1) / d)
    s2 = np.sum(np.cos(2.0 * np.pi * X), axis=1) / d
    return -20.0 * np.exp(-0.2 * s1) - np.exp(s2) + 20.0 + np.e


class Continuous(Problem):
    family = "continu"

    def __init__(self, name, func, dim, lb, ub, target, evals_per_dim=1000):
        self.name = "%s-%d" % (name, dim)
        self.func = func
        self.dim = dim
        self.lb, self.ub = float(lb), float(ub)
        self.optimum = 0.0
        self.target = target
        self.max_evals = evals_per_dim * dim

    def evaluate(self, X):
        return self.func(X)


# ---------------------------------------------------------------------------
# Famille 2 : sac à dos 0/1
# ---------------------------------------------------------------------------
class Knapsack(Problem):
    """Sac à dos 0/1, PSO binaire (sigmoïde). On MINIMISE f = -valeur.
    Les solutions infaisables sont réparées en retirant d'abord les objets de plus
    faible ratio valeur/poids (réparation de Lamarck : la solution réparée remplace x)."""
    family = "sac à dos"
    binary = True

    def __init__(self, n_items, kind, seed, cap_ratio=0.5, max_evals=20000, success_gap=0.01):
        rng = np.random.default_rng(seed)
        w = rng.integers(10, 101, n_items)
        if kind == "unc":            # non corrélé
            v = rng.integers(10, 101, n_items)
        elif kind == "weak":         # faiblement corrélé
            v = np.maximum(1, w + rng.integers(-10, 11, n_items))
        elif kind == "strong":       # fortement corrélé (difficile)
            v = w + 10
        else:
            raise ValueError("kind doit être 'unc', 'weak' ou 'strong'")
        self.w = w.astype(float)
        self.v = v.astype(float)
        self.cap = float(int(cap_ratio * w.sum()))
        self.dim = n_items
        self.name = "KP-%d-%s" % (n_items, kind)
        self.lb, self.ub = 0.0, 1.0
        self.max_evals = max_evals
        opt_value = self._dp_optimum(w, v, int(self.cap))
        self.optimum = -float(opt_value)
        self.target = -(1.0 - success_gap) * float(opt_value)   # écart <= 1 % de l'optimum
        self._order = np.argsort(self.v / self.w)                # ratio croissant
        self._w_sorted = self.w[self._order]

    @property
    def span(self):
        return 8.0           # vitesses logistiques bornées dans [-4, 4]

    @property
    def vmax(self):
        return 4.0

    @staticmethod
    def _dp_optimum(w, v, cap):
        dp = np.zeros(cap + 1)
        for wi, vi in zip(w, v):
            new = dp.copy()
            new[wi:] = np.maximum(dp[wi:], dp[:cap + 1 - wi] + vi)
            dp = new
        return dp[cap]

    def random_positions(self, rng, n):
        return (rng.random((n, self.dim)) < 0.5).astype(float)

    def repair(self, X):
        sel = X[:, self._order]
        wsel = sel * self._w_sorted
        excess = wsel.sum(axis=1) - self.cap
        cum_before = np.cumsum(wsel, axis=1) - wsel
        remove = (cum_before < excess[:, None]) & (sel > 0) & (excess[:, None] > 0)
        sel = np.where(remove, 0.0, sel)
        out = np.empty_like(X)
        out[:, self._order] = sel
        return out

    def evaluate(self, X):
        value = X @ self.v
        over = np.maximum(0.0, X @ self.w - self.cap)      # sécurité (nul après réparation)
        return -value + 1e3 * over


# ---------------------------------------------------------------------------
# Jeu d'instances par défaut
# ---------------------------------------------------------------------------
def default_problems():
    return [
        Continuous("Sphere", _sphere, 30, -100.0, 100.0, target=1e-6),
        Continuous("Rastrigin", _rastrigin, 10, -5.12, 5.12, target=1.0),
        Continuous("Rastrigin", _rastrigin, 30, -5.12, 5.12, target=1.0),
        Continuous("Rosenbrock", _rosenbrock, 10, -5.0, 10.0, target=1e-1),
        Continuous("Rosenbrock", _rosenbrock, 30, -5.0, 10.0, target=1e-1),
        Continuous("Ackley", _ackley, 30, -32.768, 32.768, target=1e-3),
        Knapsack(50, "unc", seed=1),
        Knapsack(100, "weak", seed=2),
        Knapsack(200, "strong", seed=3),
    ]
