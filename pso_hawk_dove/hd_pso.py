# -*- coding: utf-8 -*-
"""
Module ALGORITHME HYBRIDE : PSO-HD = PSO + jeu Faucon-Colombe.

À chaque itération, chaque particule tire son rôle : Faucon avec probabilité p, Colombe sinon
(p = stratégie mixte de la population, mise à jour par game.HawkDoveGame).
Le rôle fixe les paramètres de SA mise à jour de vitesse :

    Faucon  (exploitation) : (w, c1, c2) = hawk  -> forte attraction vers gbest, pas de bruit
    Colombe (exploration)  : (w, c1, c2) = dove  -> forte inertie, attraction faible vers gbest,
                             bruit gaussien d'écart-type sigma0 (1 - t/T) * amplitude de l'espace
                             (bruit décroissant : l'essaim peut encore converger en fin de run)

Ce que le jeu modifie dans l'algorithme : la répartition exploitation / exploration de l'essaim,
qui n'est plus figée mais s'adapte au succès (V) et à l'entassement (C) de l'essaim.
"""

import numpy as np

from game import HawkDoveGame
from pso import PSO


class HDPSO(PSO):
    MODE_NAMES = {"replicator": "PSO-HD", "ess": "PSO-HD-ESS", "fixed": "PSO-HD-fixe"}

    # Valeurs par défaut : obtenues par recherche aléatoire (tune.py) sur des instances et des graines
    # DISTINCTES de l'évaluation. Un premier réglage (p_min = 0.05, bruit des colombes) s'était avéré
    # défaillant : V s'effondrait, p tombait à p_min et l'essaim restait « tout colombes » (état absorbant).
    def __init__(self, n_particles=30, mode="replicator", hawk=(0.4, 1.5, 2.0), dove=(0.9, 1.5, 1.5),
                 sigma0=0.0, p_init=0.3, eta=4.0, beta=0.6, p_min=0.3, p_max=0.95, name=None):
        super().__init__(n_particles=n_particles, name=name or self.MODE_NAMES[mode])
        self.hawk, self.dove, self.sigma0 = hawk, dove, sigma0
        self.game_kwargs = dict(p_init=p_init, eta=eta, beta=beta, p_min=p_min, p_max=p_max, mode=mode)
        self.game = None
        self._realized = []

    def begin_run(self, problem):
        self.game = HawkDoveGame(**self.game_kwargs)     # état du jeu remis à zéro à chaque run
        self._realized = []

    def particle_params(self, t, T, rng, problem):
        is_hawk = rng.random(self.n) < self.game.p                 # tirage du rôle de chaque particule
        self._realized.append(float(is_hawk.mean()))
        pick = lambda h, d: np.where(is_hawk, h, d)[:, None]
        w = pick(self.hawk[0], self.dove[0])
        c1 = pick(self.hawk[1], self.dove[1])
        c2 = pick(self.hawk[2], self.dove[2])
        sigma = np.where(is_hawk, 0.0, self.sigma0 * (1.0 - t / T) * problem.span)[:, None]
        return w, c1, c2, sigma

    def after_iteration(self, info):
        self.game.update(info["improved_frac"], info["diversity_rel"])

    def trace(self):
        return {"p": np.array(self.game.hist["p"]), "V": np.array(self.game.hist["V"]),
                "C": np.array(self.game.hist["C"]), "hawk_frac": np.array(self._realized)}
