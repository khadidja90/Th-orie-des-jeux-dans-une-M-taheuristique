# -*- coding: utf-8 -*-
"""
Module THÉORIE DES JEUX : jeu Faucon-Colombe (Hawk-Dove) pour réguler exploitation / exploration.

JOUEURS      les particules de l'essaim.
STRATÉGIES   Faucon (Hawk) = exploiter : forte attraction vers le meilleur global, faible inertie.
             Colombe (Dove) = explorer  : forte inertie, faible attraction globale, bruit gaussien.
ÉTAT         p = proportion de faucons dans l'essaim = stratégie mixte (p, 1-p) de la population.

GAINS (matrice, V et C dans [0, 1]) :
                    Faucon        Colombe
        Faucon   (V - C) / 2         V
        Colombe       0            V / 2
  V = valeur de l'exploitation  : fraction de particules ayant amélioré leur meilleure position
                                  à l'itération courante, lissée par moyenne mobile exponentielle (beta).
  C = coût du conflit Faucon-Faucon = 1 - diversité relative de l'essaim
                                  (diversité courante / diversité initiale, bornée à 1) :
                                  plus l'essaim est entassé, plus exploiter à plusieurs est redondant.

GAINS ESPÉRÉS pour une proportion p de faucons :
        u_F(p) = p (V - C)/2 + (1 - p) V          u_D(p) = (1 - p) V/2
        u_moy  = p u_F + (1 - p) u_D              u_F - u_D = (V - C p) / 2

RÈGLE DE MISE À JOUR  (réplicateur discret, intensité de sélection eta) :
        p <- p (1 + eta (u_F - u_moy))  =  p + eta p (1 - p) (V - C p) / 2        puis écrêtage [p_min, p_max]
  Point d'équilibre intérieur (ESS mixte) quand C > V :  p* = V / C.
  Si V >= C, l'exploitation domine (p -> p_max).

MODES : 'replicator' (défaut) | 'ess' (p = V/C directement) | 'fixed' (p constant : ablation, sans jeu).
"""

import numpy as np


class HawkDoveGame:
    def __init__(self, p_init=0.5, eta=2.0, beta=0.3, p_min=0.05, p_max=0.95, mode="replicator"):
        if mode not in ("replicator", "ess", "fixed"):
            raise ValueError("mode doit être 'replicator', 'ess' ou 'fixed'")
        self.p = float(p_init)
        self.eta, self.beta = eta, beta
        self.p_min, self.p_max = p_min, p_max
        self.mode = mode
        self.V = None                      # gain V lissé
        self.hist = {"p": [], "V": [], "C": []}

    # ---- éléments du jeu -----------------------------------------------------------
    @staticmethod
    def payoff_matrix(V, C):
        """Matrice de gains du joueur ligne : lignes/colonnes = (Faucon, Colombe)."""
        return np.array([[(V - C) / 2.0, V],
                         [0.0,           V / 2.0]])

    @staticmethod
    def expected_payoffs(p, V, C):
        """(u_Faucon, u_Colombe, u_moyen) face à une population de proportion p de faucons."""
        uF = p * (V - C) / 2.0 + (1.0 - p) * V
        uD = (1.0 - p) * V / 2.0
        return uF, uD, p * uF + (1.0 - p) * uD

    @staticmethod
    def ess(V, C):
        """Stratégie évolutivement stable : proportion de faucons à l'équilibre."""
        return 1.0 if C <= V else V / C

    # ---- mise à jour ---------------------------------------------------------------
    def update(self, improved_frac, diversity_rel):
        """Mesure V et C sur l'essaim, puis met à jour la proportion p de faucons."""
        v_raw = float(np.clip(improved_frac, 0.0, 1.0))
        self.V = v_raw if self.V is None else (1.0 - self.beta) * self.V + self.beta * v_raw
        V = self.V
        C = float(np.clip(1.0 - diversity_rel, 0.0, 1.0))

        if self.mode == "replicator":
            uF, uD, ubar = self.expected_payoffs(self.p, V, C)
            self.p = self.p * (1.0 + self.eta * (uF - ubar))
        elif self.mode == "ess":
            self.p = self.ess(V, C) if V > 0 else self.p_min
        # mode 'fixed' : p inchangé
        self.p = float(np.clip(self.p, self.p_min, self.p_max))

        self.hist["p"].append(self.p)
        self.hist["V"].append(V)
        self.hist["C"].append(C)
