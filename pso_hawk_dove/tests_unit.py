# -*- coding: utf-8 -*-
"""Tests unitaires : python -m unittest tests_unit -v   (SciPy n'est utilisé qu'ici, pour valider stats.py)."""

import itertools
import unittest

import numpy as np

from game import HawkDoveGame
from hd_pso import HDPSO
from problems import Continuous, Knapsack, _rastrigin, _sphere
from pso import PSO
from stats import holm, wilcoxon_signed_rank


class TestGame(unittest.TestCase):
    def test_payoff_matrix(self):
        M = HawkDoveGame.payoff_matrix(0.6, 0.9)
        np.testing.assert_allclose(M, [[-0.15, 0.6], [0.0, 0.3]])

    def test_expected_payoffs_identity(self):
        # u_F - u_D = (V - C p) / 2   et   u_moy = p u_F + (1-p) u_D
        for p, V, C in [(0.3, 0.5, 0.8), (0.9, 0.2, 0.1), (0.5, 1.0, 1.0)]:
            uF, uD, ub = HawkDoveGame.expected_payoffs(p, V, C)
            self.assertAlmostEqual(uF - uD, (V - C * p) / 2.0)
            self.assertAlmostEqual(ub, p * uF + (1 - p) * uD)

    def test_ess(self):
        self.assertAlmostEqual(HawkDoveGame.ess(0.3, 0.6), 0.5)       # V/C si C > V
        self.assertEqual(HawkDoveGame.ess(0.7, 0.4), 1.0)             # sinon, tous faucons

    def test_replicator_converges_to_ess(self):
        g = HawkDoveGame(p_init=0.9, eta=2.0, beta=1.0, p_min=0.01, p_max=0.99)
        # V constant = 0.3 (improved_frac), C = 0.6 (diversité relative 0.4)  =>  p* = 0.5
        for _ in range(400):
            g.update(0.3, 0.4)
        self.assertAlmostEqual(g.p, 0.5, places=3)

    def test_replicator_bounds_and_fixed_mode(self):
        g = HawkDoveGame(p_init=0.5, mode="replicator", p_min=0.2, p_max=0.9)
        for _ in range(200):
            g.update(0.0, 0.0)
            self.assertTrue(0.2 <= g.p <= 0.9)
        f = HawkDoveGame(p_init=0.4, mode="fixed")
        for _ in range(10):
            f.update(0.9, 0.1)
        self.assertEqual(f.p, 0.4)


class TestStats(unittest.TestCase):
    def test_wilcoxon_matches_scipy(self):
        from scipy.stats import wilcoxon
        rng = np.random.default_rng(0)
        for shift in (0.0, 0.3, 1.0):
            a = rng.normal(shift, 1.0, 30)
            b = rng.normal(0.0, 1.0, 30)
            _, p_mine, _ = wilcoxon_signed_rank(a, b)
            p_ref = wilcoxon(a, b, zero_method="wilcox", correction=True, method="approx").pvalue
            self.assertAlmostEqual(p_mine, p_ref, places=6)

    def test_wilcoxon_with_ties_and_zeros(self):
        from scipy.stats import wilcoxon
        a = np.array([1, 2, 2, 3, 5, 5, 6, 7, 9, 9, 10, 12, 12, 13.0])
        b = np.array([1, 1, 3, 3, 4, 6, 4, 8, 6, 8, 12, 9, 11, 10.0])
        _, p_mine, _ = wilcoxon_signed_rank(a, b)
        p_ref = wilcoxon(a, b, zero_method="wilcox", correction=True, method="approx").pvalue
        self.assertAlmostEqual(p_mine, p_ref, places=6)

    def test_identical_samples(self):
        a = np.arange(10.0)
        self.assertEqual(wilcoxon_signed_rank(a, a)[1], 1.0)

    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


class TestProblems(unittest.TestCase):
    def test_functions_at_optimum(self):
        self.assertAlmostEqual(float(_sphere(np.zeros((1, 5)))[0]), 0.0)
        self.assertAlmostEqual(float(_rastrigin(np.zeros((1, 5)))[0]), 0.0)

    def test_knapsack_dp_vs_bruteforce(self):
        kp = Knapsack(12, "weak", seed=5)
        best = -np.inf
        for bits in itertools.product([0.0, 1.0], repeat=12):
            x = np.array(bits)
            if x @ kp.w <= kp.cap:
                best = max(best, x @ kp.v)
        self.assertAlmostEqual(-kp.optimum, best)

    def test_knapsack_repair_feasible_and_idempotent(self):
        kp = Knapsack(40, "strong", seed=7)
        rng = np.random.default_rng(1)
        X = (rng.random((50, 40)) < 0.9).astype(float)             # très surchargé
        R = kp.repair(X)
        self.assertTrue(np.all(R @ kp.w <= kp.cap + 1e-9))
        self.assertTrue(np.all(R <= X))                            # on ne fait que retirer des objets
        np.testing.assert_array_equal(kp.repair(R), R)             # idempotent
        feasible = X[(X @ kp.w) <= kp.cap]
        if len(feasible):
            np.testing.assert_array_equal(kp.repair(feasible), feasible)


class TestAlgorithms(unittest.TestCase):
    def setUp(self):
        self.prob = Continuous("Sphere", _sphere, 10, -100.0, 100.0, target=1e-6, evals_per_dim=300)

    def test_reproducible(self):
        r1, r2 = PSO(20).run(self.prob, 3), PSO(20).run(self.prob, 3)
        self.assertEqual(r1.best_f, r2.best_f)
        h1, h2 = HDPSO(20).run(self.prob, 3), HDPSO(20).run(self.prob, 3)
        self.assertEqual(h1.best_f, h2.best_f)

    def test_history_monotone_and_budget(self):
        for alg in (PSO(20), HDPSO(20)):
            r = alg.run(self.prob, 0)
            self.assertTrue(np.all(np.diff(r.history) <= 0))
            self.assertLessEqual(r.evals, self.prob.max_evals)
            self.assertEqual(r.best_f, r.history[-1])

    def test_same_initial_swarm_for_all_algorithms(self):
        # même graine => même meilleure valeur à l'initialisation, quel que soit l'algorithme
        h = [a.run(self.prob, 11).history[0] for a in (PSO(20), HDPSO(20), HDPSO(20, mode="fixed"))]
        self.assertEqual(h[0], h[1])
        self.assertEqual(h[1], h[2])

    def test_pso_improves_on_sphere(self):
        r = PSO(20).run(self.prob, 0)
        self.assertLess(r.best_f, r.history[0] * 1e-3)

    def test_hd_trace(self):
        r = HDPSO(20).run(self.prob, 0)
        T = len(r.history) - 1
        for k in ("p", "V", "C", "hawk_frac"):
            self.assertEqual(len(r.extras[k]), T)
        self.assertTrue(np.all((r.extras["p"] >= 0.3) & (r.extras["p"] <= 0.95)))

    def test_fixed_mode_keeps_p(self):
        r = HDPSO(20, mode="fixed", p_init=0.3).run(self.prob, 0)
        self.assertTrue(np.allclose(r.extras["p"], 0.3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
