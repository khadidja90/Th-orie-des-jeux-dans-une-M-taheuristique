# -*- coding: utf-8 -*-
"""
Réglage des paramètres du PSO-HD (recherche aléatoire).

Pour éviter de régler l'algorithme sur les résultats d'évaluation :
  - instances de RÉGLAGE différentes de celles de l'évaluation (dimension 20, autre instance de sac à dos) ;
  - graines de RÉGLAGE 1000..1004 (l'évaluation utilise 0..29).
Critère : rang moyen (sur les instances de réglage) de la moyenne de best_f, PSO-std inclus comme repère.

Usage : python tune.py [--n-configs 60] [--n-seeds 5]
"""

import argparse
import json

import numpy as np

from hd_pso import HDPSO
from problems import Continuous, Knapsack, _ackley, _rastrigin, _rosenbrock
from pso import PSO


def tuning_problems():
    return [
        Continuous("Rastrigin", _rastrigin, 20, -5.12, 5.12, target=1.0),
        Continuous("Rosenbrock", _rosenbrock, 20, -5.0, 10.0, target=1e-1),
        Continuous("Ackley", _ackley, 20, -32.768, 32.768, target=1e-3),
        Knapsack(80, "weak", seed=99),
    ]


def sample_config(rng):
    return {
        "hawk": (float(rng.choice([0.4, 0.5, 0.6, 0.729])), float(rng.choice([1.0, 1.5])),
                 float(rng.choice([1.5, 2.0, 2.2]))),
        "dove": (float(rng.choice([0.729, 0.8, 0.9])), float(rng.choice([1.5, 2.0])),
                 float(rng.choice([0.8, 1.2, 1.5]))),
        "sigma0": float(rng.choice([0.0, 0.005, 0.01, 0.02])),
        "p_min": float(rng.choice([0.05, 0.1, 0.2, 0.3])),
        "eta": float(rng.choice([1.0, 2.0, 4.0])),
        "beta": float(rng.choice([0.1, 0.3, 0.6])),
        "p_init": float(rng.choice([0.3, 0.5, 0.7])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-configs", type=int, default=60)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--out", default="tuned_params.json")
    args = ap.parse_args()

    probs = tuning_problems()
    seeds = [1000 + i for i in range(args.n_seeds)]
    rng = np.random.default_rng(123)
    configs = [sample_config(rng) for _ in range(args.n_configs)]

    def score(alg):
        return [float(np.mean([alg.run(p, s).best_f for s in seeds])) for p in probs]

    all_scores = [score(PSO(30))]                      # repère : PSO standard
    for i, c in enumerate(configs):
        all_scores.append(score(HDPSO(30, mode="replicator", **c)))
        print("\rconfig %d/%d" % (i + 1, len(configs)), end="", flush=True)
    print()

    S = np.array(all_scores)                           # (1 + n_configs, n_problems)
    ranks = np.argsort(np.argsort(S, axis=0), axis=0) + 1
    mean_rank = ranks.mean(axis=1)
    best = int(np.argmin(mean_rank[1:]))
    print("rang moyen PSO-std : %.1f / %d" % (mean_rank[0], len(S)))
    print("meilleure config   : rang moyen %.1f" % mean_rank[1 + best])
    print("moyennes (config retenue) :", dict(zip([p.name for p in probs], S[1 + best].round(3))))
    print("moyennes (PSO-std)        :", dict(zip([p.name for p in probs], S[0].round(3))))
    print(json.dumps(configs[best], indent=2))
    with open(args.out, "w") as f:
        json.dump(configs[best], f, indent=2)


if __name__ == "__main__":
    main()
