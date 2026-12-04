# -*- coding: utf-8 -*-
"""
Module EXPÉRIENCES.

  make_algorithms()      algorithmes comparés (références + variantes du PSO-HD)
  run_experiment(...)    N exécutions indépendantes par (problème, algorithme), graines appariées
  run_sensitivity(...)   étude de sensibilité sur les paramètres du jeu
Les résultats bruts sont sérialisés avec pickle (bibliothèque standard).
"""

import csv
import os
import pickle
import sys
import time

import numpy as np

from hd_pso import HDPSO
from pso import PSO


def make_algorithms(n_particles=30):
    """Références : PSO standard (constriction de Clerc) et PSO à inertie décroissante.
    Ablations : PSO-HD-fixe (mêmes rôles, p = 0.5 constant, SANS jeu) et PSO-HD-ESS.
    Méthode proposée : PSO-HD (réplicateur)."""
    return {
        "PSO-std": PSO(n_particles),
        "PSO-LDW": PSO(n_particles, w=0.9, c1=2.0, c2=2.0, w_end=0.4, name="PSO-LDW"),
        "PSO-HD-fixe": HDPSO(n_particles, mode="fixed"),
        "PSO-HD-ESS": HDPSO(n_particles, mode="ess"),
        "PSO-HD": HDPSO(n_particles, mode="replicator"),
    }


def _progress(msg):
    sys.stdout.write("\r" + msg.ljust(78))
    sys.stdout.flush()


def run_experiment(problems, algorithms, n_runs=30, seed0=0, out_dir=None, verbose=True):
    """Renvoie une liste de dicts (un par run). Même graine => même essaim initial pour tous."""
    rows = []
    total = len(problems) * len(algorithms) * n_runs
    done, t_start = 0, time.perf_counter()
    for prob in problems:
        for alg_name, alg in algorithms.items():
            for r in range(n_runs):
                seed = seed0 + r
                res = alg.run(prob, seed)
                rows.append({
                    "problem": prob.name, "family": prob.family, "algorithm": alg_name, "run": r, "seed": seed,
                    "best_f": res.best_f, "optimum": prob.optimum, "target": prob.target,
                    "success": bool(res.best_f <= prob.target), "evals_to_target": res.evals_to_target,
                    "time": res.time, "evals": res.evals, "history": res.history, "extras": res.extras,
                })
                done += 1
                if verbose and (done % 10 == 0 or done == total):
                    el = time.perf_counter() - t_start
                    _progress("[%d/%d] %s | %s   (%.0fs)" % (done, total, prob.name, alg_name, el))
    if verbose:
        print()
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "raw_results.pkl"), "wb") as f:
            pickle.dump(rows, f)
        _write_runs_csv(rows, os.path.join(out_dir, "runs.csv"))
    return rows


def _write_runs_csv(rows, path):
    keys = ["problem", "family", "algorithm", "run", "seed", "best_f", "optimum", "target", "success",
            "evals_to_target", "time", "evals"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([r[k] for k in keys])


# ---------------------------------------------------------------------------
# Étude de sensibilité : on fait varier UN paramètre à la fois, les autres restent par défaut
# ---------------------------------------------------------------------------
DEFAULT_GRID = {
    "eta":    [0.5, 1.0, 2.0, 4.0, 8.0],        # intensité de sélection du réplicateur
    "sigma0": [0.0, 0.01, 0.02, 0.05, 0.1],     # bruit initial des colombes
    "beta":   [0.1, 0.3, 0.6, 1.0],             # lissage de V (1.0 = pas de lissage)
    "p_init": [0.1, 0.3, 0.5, 0.7, 0.9],        # proportion initiale de faucons
}


def run_sensitivity(problems, grid=None, n_runs=30, seed0=0, out_dir=None, n_particles=30, verbose=True):
    """Renvoie une liste de dicts : (problem, param, value, run, best_f, success)."""
    grid = grid or DEFAULT_GRID
    rows = []
    total = len(problems) * sum(len(v) for v in grid.values()) * n_runs
    done, t_start = 0, time.perf_counter()
    for prob in problems:
        for param, values in grid.items():
            for val in values:
                alg = HDPSO(n_particles, mode="replicator", **{param: val})
                for r in range(n_runs):
                    res = alg.run(prob, seed0 + r)
                    rows.append({"problem": prob.name, "param": param, "value": val, "run": r,
                                 "best_f": res.best_f, "success": bool(res.best_f <= prob.target)})
                    done += 1
                    if verbose and (done % 10 == 0 or done == total):
                        _progress("[sensibilité %d/%d] %s | %s=%s  (%.0fs)" %
                                  (done, total, prob.name, param, val, time.perf_counter() - t_start))
    if verbose:
        print()
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "sensitivity.pkl"), "wb") as f:
            pickle.dump(rows, f)
        with open(os.path.join(out_dir, "sensitivity.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["problem", "param", "value", "run", "best_f", "success"])
            for r in rows:
                w.writerow([r[k] for k in ("problem", "param", "value", "run", "best_f", "success")])
    return rows
