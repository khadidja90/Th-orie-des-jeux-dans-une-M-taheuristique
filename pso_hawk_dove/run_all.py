# -*- coding: utf-8 -*-
"""
Point d'entrée.

    python run_all.py                       # 30 runs, tous les problèmes, rapport dans results/
    python run_all.py --sensitivity         # + étude de sensibilité (3 instances, 30 runs par valeur)
    python run_all.py --quick               # essai rapide (5 runs, budgets réduits)
    python run_all.py --only Rastrigin KP   # seulement les problèmes dont le nom contient ces mots
    python run_all.py --reanalyse           # refait tableaux et figures depuis results/*.pkl
"""

import argparse
import os
import pickle

from analysis import make_report
from experiments import make_algorithms, run_experiment, run_sensitivity
from problems import default_problems

DEFAULTS = {"eta": 4.0, "sigma0": 0.0, "beta": 0.6, "p_init": 0.3}       # = valeurs par défaut du PSO-HD
SENSITIVITY_PROBLEMS = ("Rastrigin-30", "Rosenbrock-30", "KP-100-weak")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30, help="exécutions indépendantes par configuration (défaut 30)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="essai rapide : 5 runs et budgets divisés par 5")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--only", nargs="*", help="filtre sur le nom des problèmes")
    ap.add_argument("--reanalyse", action="store_true")
    args = ap.parse_args()

    if args.reanalyse:
        with open(os.path.join(args.out, "raw_results.pkl"), "rb") as f:
            rows = pickle.load(f)
        spath = os.path.join(args.out, "sensitivity.pkl")
        srows = None
        if os.path.exists(spath):
            with open(spath, "rb") as f:
                srows = pickle.load(f)
        make_report(rows, args.out, srows, DEFAULTS)
        print("Rapport régénéré dans", args.out)
        return

    n_runs = 5 if args.quick else args.runs
    probs = default_problems()
    if args.only:
        probs = [p for p in probs if any(k.lower() in p.name.lower() for k in args.only)]
    if args.quick:
        for p in probs:
            p.max_evals = max(3000, p.max_evals // 5)

    algs = make_algorithms()
    print("Problèmes :", ", ".join(p.name for p in probs))
    print("Algorithmes :", ", ".join(algs))
    print("%d exécutions indépendantes par configuration (graines %d..%d)\n" %
          (n_runs, args.seed0, args.seed0 + n_runs - 1))
    rows = run_experiment(probs, algs, n_runs=n_runs, seed0=args.seed0, out_dir=args.out)

    srows = None
    if args.sensitivity:
        sprobs = [p for p in probs if p.name in SENSITIVITY_PROBLEMS] or probs[:1]
        srows = run_sensitivity(sprobs, n_runs=n_runs, seed0=args.seed0, out_dir=args.out)

    table, comps, wtl = make_report(rows, args.out, srows, DEFAULTS)
    print("\nBilan de PSO-HD (victoires / égalités / défaites, Wilcoxon + Holm) :")
    for alg, d in wtl.items():
        print("  contre %-12s : %d / %d / %d" % (alg, d["+"], d["="], d["-"]))
    print("\nFichiers écrits dans '%s/' : tables.md, summary.csv, wilcoxon.csv, runs.csv, *.png" % args.out)


if __name__ == "__main__":
    main()
