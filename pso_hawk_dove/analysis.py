# -*- coding: utf-8 -*-
"""
Module ANALYSE : tableaux (Markdown/CSV), tests statistiques et figures.

Figures (matplotlib, importé de façon optionnelle : seulement pour tracer ; tableaux sans matplotlib) :
  convergence.png      courbes de convergence moyennes (30 runs) par problème
  boxplots.png         dispersion de la meilleure valeur finale
  game_dynamics.png    proportion de faucons p, gains V et C au fil des itérations (PSO-HD)
  sensitivity.png      sensibilité aux paramètres du jeu
"""

import csv
import os

import numpy as np

from stats import holm, verdict, wilcoxon_signed_rank

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_PLT = True
except Exception:          # matplotlib absent : on produit seulement les tableaux
    HAVE_PLT = False

REF_METHOD = "PSO-HD"
COLORS = {"PSO-std": "#7f7f7f", "PSO-LDW": "#1f77b4", "PSO-HD-fixe": "#ff7f0e",
          "PSO-HD-ESS": "#2ca02c", "PSO-HD": "#d62728"}


def _fmt(x):
    return "%.3g" % x if np.isfinite(x) else "—"


def group_rows(rows):
    g = {}
    for r in rows:
        g.setdefault((r["problem"], r["algorithm"]), []).append(r)
    for k in g:
        g[k].sort(key=lambda r: r["run"])
    return g


def problem_order(rows):
    seen = []
    for r in rows:
        if r["problem"] not in seen:
            seen.append(r["problem"])
    return seen


def algorithm_order(rows):
    seen = []
    for r in rows:
        if r["algorithm"] not in seen:
            seen.append(r["algorithm"])
    return seen


# ---------------------------------------------------------------------------
# Tableau récapitulatif
# ---------------------------------------------------------------------------
def summary_table(rows):
    g = group_rows(rows)
    out = []
    for prob in problem_order(rows):
        for alg in algorithm_order(rows):
            rs = g[(prob, alg)]
            f = np.array([r["best_f"] for r in rs])
            ev = np.array([r["evals_to_target"] for r in rs], dtype=float)
            ok = np.isfinite(ev)
            out.append({"problem": prob, "algorithm": alg, "n_runs": len(rs),
                        "best": f.min(), "mean": f.mean(), "std": f.std(ddof=1) if len(f) > 1 else 0.0,
                        "median": float(np.median(f)), "success_rate": float(np.mean([r["success"] for r in rs])),
                        "evals_to_target": float(ev[ok].mean()) if ok.any() else float("nan"),
                        "time": float(np.mean([r["time"] for r in rs]))})
    return out


def summary_markdown(table):
    lines = ["| Problème | Algorithme | Meilleur | Moyenne | Écart-type | Médiane | Succès | Éval. moy. au succès | Temps (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    prev = None
    for r in table:
        name = r["problem"] if r["problem"] != prev else ""
        prev = r["problem"]
        lines.append("| %s | %s | %s | %s | %s | %s | %.0f %% | %s | %.2f |" % (
            name, r["algorithm"], _fmt(r["best"]), _fmt(r["mean"]), _fmt(r["std"]), _fmt(r["median"]),
            100 * r["success_rate"], _fmt(r["evals_to_target"]), r["time"]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tests de Wilcoxon appariés (PSO-HD contre chaque autre algorithme)
# ---------------------------------------------------------------------------
def wilcoxon_table(rows, method=REF_METHOD, alpha=0.05):
    g = group_rows(rows)
    comps = []
    for prob in problem_order(rows):
        a = np.array([r["best_f"] for r in g[(prob, method)]])
        for alg in algorithm_order(rows):
            if alg == method:
                continue
            b = np.array([r["best_f"] for r in g[(prob, alg)]])
            W, p, n_eff = wilcoxon_signed_rank(a, b)
            comps.append({"problem": prob, "versus": alg, "W": W, "p": p, "n_eff": n_eff,
                          "median_diff": float(np.median(a - b)), "a": a, "b": b})
    padj = holm([c["p"] for c in comps])
    for c, pa in zip(comps, padj):
        c["p_holm"] = float(pa)
        c["verdict"] = verdict(c["a"], c["b"], pa, alpha)
        del c["a"], c["b"]
    return comps


def wilcoxon_markdown(comps, method=REF_METHOD):
    lines = ["| Problème | %s contre | Δ médiane (HD − autre) | p brute | p (Holm) | Verdict |" % method,
             "|---|---|---|---|---|---|"]
    prev = None
    for c in comps:
        name = c["problem"] if c["problem"] != prev else ""
        prev = c["problem"]
        lines.append("| %s | %s | %s | %.3g | %.3g | %s |" % (name, c["versus"], _fmt(c["median_diff"]),
                                                              c["p"], c["p_holm"], c["verdict"]))
    lines.append("")
    lines.append("Verdict (minimisation, α = 0,05, p ajustée par Holm) : « + » = %s significativement meilleur ; "
                 "« − » = significativement moins bon ; « = » = pas de différence significative." % method)
    return "\n".join(lines)


def win_tie_loss(comps):
    out = {}
    for c in comps:
        d = out.setdefault(c["versus"], {"+": 0, "=": 0, "-": 0})
        d[c["verdict"]] += 1
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _grid(n):
    ncol = 3 if n > 4 else min(n, 2)
    return (n + ncol - 1) // ncol, ncol


def _curve(rs, optimum):
    H = np.vstack([r["history"] for r in rs])
    mean = H.mean(axis=0)
    npart = rs[0]["evals"] / H.shape[1]
    x = npart * (np.arange(H.shape[1]) + 1)
    if optimum is not None and optimum < 0:                      # sac à dos : écart relatif à l'optimum (%)
        y = 100.0 * (mean - optimum) / abs(optimum)
        return x, np.maximum(y, 1e-4), "écart à l'optimum (%)"
    return x, np.maximum(mean - (optimum or 0.0), 1e-12), "f − f*"


def plot_convergence(rows, path):
    if not HAVE_PLT:
        return
    g = group_rows(rows)
    probs, algs = problem_order(rows), algorithm_order(rows)
    nr, nc = _grid(len(probs))
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.8 * nr), squeeze=False)
    for ax, prob in zip(axes.ravel(), probs):
        for alg in algs:
            rs = g[(prob, alg)]
            x, y, ylabel = _curve(rs, rs[0]["optimum"])
            ax.plot(x, y, label=alg, color=COLORS.get(alg), lw=2.0 if alg == REF_METHOD else 1.3)
        ax.set_yscale("log")
        ax.set_title(prob)
        ax.set_xlabel("évaluations")
        ax.set_ylabel(ylabel + " (moyenne)")
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(probs):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle("Courbes de convergence moyennes (%d exécutions indépendantes)" % len(g[(probs[0], algs[0])]))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_boxplots(rows, path):
    if not HAVE_PLT:
        return
    g = group_rows(rows)
    probs, algs = problem_order(rows), algorithm_order(rows)
    nr, nc = _grid(len(probs))
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.8 * nr), squeeze=False)
    for ax, prob in zip(axes.ravel(), probs):
        data = [[r["best_f"] for r in g[(prob, a)]] for a in algs]
        bp = ax.boxplot(data, patch_artist=True)                 # compatible toutes versions de matplotlib
        ax.set_xticks(range(1, len(algs) + 1))
        ax.set_xticklabels([a.replace("PSO-", "") for a in algs])
        for patch, a in zip(bp["boxes"], algs):
            patch.set_facecolor(COLORS.get(a, "#cccccc"))
            patch.set_alpha(0.6)
        ax.set_title(prob)
        ax.set_ylabel("meilleure valeur finale")
        ax.tick_params(axis="x", labelrotation=30)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(probs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_game_dynamics(rows, path, method=REF_METHOD):
    """Évolution des quantités propres au jeu : p (proportion de faucons), V et C."""
    if not HAVE_PLT:
        return
    g = group_rows(rows)
    probs = problem_order(rows)
    nr, nc = _grid(len(probs))
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.8 * nr), squeeze=False)
    for ax, prob in zip(axes.ravel(), probs):
        rs = g[(prob, method)]
        P = np.vstack([r["extras"]["p"] for r in rs])
        V = np.vstack([r["extras"]["V"] for r in rs]).mean(axis=0)
        C = np.vstack([r["extras"]["C"] for r in rs]).mean(axis=0)
        t = np.arange(1, P.shape[1] + 1)
        ax.plot(t, P.mean(axis=0), color="#d62728", lw=2, label="p (faucons)")
        ax.fill_between(t, P.mean(axis=0) - P.std(axis=0), P.mean(axis=0) + P.std(axis=0), color="#d62728", alpha=0.2)
        ax.plot(t, V, color="#ff7f0e", lw=1.2, label="V (succès lissé)")
        ax.plot(t, C, color="#2ca02c", lw=1.2, label="C (entassement)")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_title(prob)
        ax.set_xlabel("itération")
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(probs):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle("Dynamique du jeu Faucon-Colombe dans le %s (moyenne ± écart-type sur les runs)" % method)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sensitivity_summary(srows):
    out = {}
    for r in srows:
        out.setdefault((r["problem"], r["param"], r["value"]), []).append(r["best_f"])
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1))) for k, v in out.items()}


def sensitivity_markdown(srows, defaults):
    S = sensitivity_summary(srows)
    probs = sorted({k[0] for k in S}, key=lambda p: [r["problem"] for r in srows].index(p))
    params = []
    for r in srows:
        if r["param"] not in params:
            params.append(r["param"])
    lines = []
    for prm in params:
        vals = sorted({k[2] for k in S if k[1] == prm})
        lines.append("**%s** (défaut = %s) — moyenne ± écart-type de la meilleure valeur finale" % (prm, defaults.get(prm)))
        lines.append("")
        lines.append("| Valeur | " + " | ".join(probs) + " |")
        lines.append("|---|" + "---|" * len(probs))
        for v in vals:
            mark = " (défaut)" if v == defaults.get(prm) else ""
            lines.append("| %s%s | " % (v, mark) + " | ".join("%s ± %s" % (_fmt(S[(p, prm, v)][0]), _fmt(S[(p, prm, v)][1]))
                                                              for p in probs) + " |")
        lines.append("")
    return "\n".join(lines)


def plot_sensitivity(srows, defaults, path):
    if not HAVE_PLT:
        return
    S = sensitivity_summary(srows)
    probs = []
    params = []
    for r in srows:
        if r["problem"] not in probs:
            probs.append(r["problem"])
        if r["param"] not in params:
            params.append(r["param"])
    fig, axes = plt.subplots(len(params), len(probs), figsize=(4.4 * len(probs), 2.9 * len(params)), squeeze=False)
    for i, prm in enumerate(params):
        vals = sorted({k[2] for k in S if k[1] == prm})
        for j, prob in enumerate(probs):
            ax = axes[i][j]
            m = np.array([S[(prob, prm, v)][0] for v in vals])
            s = np.array([S[(prob, prm, v)][1] for v in vals])
            ax.errorbar(range(len(vals)), m, yerr=s, marker="o", capsize=3, color="#d62728")
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([str(v) for v in vals])
            if defaults.get(prm) in vals:
                ax.axvline(vals.index(defaults[prm]), color="gray", ls="--", lw=1)
            ax.set_title("%s — %s" % (prob, prm), fontsize=9)
            ax.grid(alpha=0.3)
    fig.suptitle("Sensibilité du PSO-HD (moyenne ± écart-type ; pointillé = valeur par défaut)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Rapport complet
# ---------------------------------------------------------------------------
def make_report(rows, out_dir, srows=None, defaults=None):
    os.makedirs(out_dir, exist_ok=True)
    table = summary_table(rows)
    comps = wilcoxon_table(rows)
    wtl = win_tie_loss(comps)

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = list(table[0].keys())
        w.writerow(keys)
        for r in table:
            w.writerow([r[k] for k in keys])
    with open(os.path.join(out_dir, "wilcoxon.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = list(comps[0].keys())
        w.writerow(keys)
        for c in comps:
            w.writerow([c[k] for k in keys])

    md = ["# Résultats", "", "## Résumé par problème et par algorithme", "", summary_markdown(table), "",
          "## Tests de Wilcoxon appariés (%s contre les autres)" % REF_METHOD, "", wilcoxon_markdown(comps), "",
          "## Bilan victoires / égalités / défaites de %s" % REF_METHOD, "",
          "| Contre | + (meilleur) | = | − (moins bon) |", "|---|---|---|---|"]
    for alg, d in wtl.items():
        md.append("| %s | %d | %d | %d |" % (alg, d["+"], d["="], d["-"]))
    if srows:
        md += ["", "## Étude de sensibilité", "", sensitivity_markdown(srows, defaults or {})]
    with open(os.path.join(out_dir, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    if HAVE_PLT:
        plot_convergence(rows, os.path.join(out_dir, "convergence.png"))
        plot_boxplots(rows, os.path.join(out_dir, "boxplots.png"))
        plot_game_dynamics(rows, os.path.join(out_dir, "game_dynamics.png"))
        if srows:
            plot_sensitivity(srows, defaults or {}, os.path.join(out_dir, "sensitivity.png"))
    return table, comps, wtl
