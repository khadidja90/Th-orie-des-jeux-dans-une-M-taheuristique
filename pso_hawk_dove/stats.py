# -*- coding: utf-8 -*-
"""
Module STATISTIQUES (NumPy + bibliothèque standard uniquement, sans SciPy).

wilcoxon_signed_rank : test de Wilcoxon des rangs signés, APPARIÉ (mêmes graines => mêmes essaims
                       initiaux pour les deux algorithmes), approximation normale avec correction
                       des ex æquo et de continuité, différences nulles écartées (méthode « wilcox »).
holm                 : correction de Holm-Bonferroni des p-valeurs (comparaisons multiples).
"""

import math

import numpy as np


def _average_ranks(x):
    """Rangs (1..n) avec rang moyen pour les ex æquo."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = np.asarray(x)[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def wilcoxon_signed_rank(a, b):
    """Test bilatéral sur les différences d = a - b. Renvoie (W, p, n_effectif)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[d != 0.0]
    n = len(d)
    if n == 0:
        return 0.0, 1.0, 0
    ranks = _average_ranks(np.abs(d))
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    W = min(w_plus, w_minus)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    _, counts = np.unique(np.abs(d), return_counts=True)
    var -= float(np.sum(counts ** 3 - counts)) / 48.0              # correction des ex æquo
    if var <= 0:
        return W, 1.0, n
    z = (W - mean + 0.5) / math.sqrt(var) if W < mean else 0.0       # correction de continuité
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return W, min(1.0, p), n


def holm(pvalues):
    """p-valeurs ajustées de Holm-Bonferroni (même ordre que l'entrée)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def verdict(a, b, p_adj, alpha=0.05):
    """Symbole de comparaison de a (la méthode proposée) à b, pour une MINIMISATION :
         '+' a significativement meilleure,  '-' significativement moins bonne,  '=' pas de différence."""
    if p_adj >= alpha:
        return "="
    return "+" if np.median(np.asarray(a) - np.asarray(b)) < 0 else "-"
