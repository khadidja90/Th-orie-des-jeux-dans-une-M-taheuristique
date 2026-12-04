# PSO + jeu Faucon-Colombe (Hawk-Dove)

Projet « Théorie des jeux dans une métaheuristique » — Python ≥ 3.8, NumPy.
SciPy n'est utilisé **que** dans `tests_unit.py` (valider notre Wilcoxon) ; matplotlib **que** pour les figures
(import optionnel : sans lui, les tableaux sont produits quand même).

## Structure

| Fichier | Rôle (partie du sujet) |
|---|---|
| `pso.py` | Algorithme de base : PSO gbest (continu + binaire), variante à inertie décroissante |
| `game.py` | **Composant théorie des jeux** : jeu Faucon-Colombe, réplicateur, ESS |
| `hd_pso.py` | Hybride PSO-HD (PSO + jeu) |
| `problems.py` | Problèmes : Sphere, Rastrigin, Rosenbrock, Ackley ; sac à dos 0/1 (optimum exact par PD) |
| `experiments.py` | 30 runs indépendants, graines appariées, étude de sensibilité |
| `stats.py` | Wilcoxon apparié (rangs signés), correction de Holm |
| `analysis.py` | Tableaux Markdown/CSV, courbes de convergence, dynamique du jeu, boxplots |
| `tune.py` | Réglage des paramètres du PSO-HD (instances et graines distinctes de l'évaluation) |
| `run_all.py` | Point d'entrée |
| `tests_unit.py` | 18 tests unitaires |
| `results/` | Résultats de l'exécution fournie (`tables.md`, `*.png`, `*.csv`) |

```bash
python run_all.py --sensitivity      # expériences complètes (~6 min sur 1 cœur) -> results/
python run_all.py --quick            # essai rapide
python run_all.py --reanalyse        # refait tableaux/figures depuis results/*.pkl
python -m unittest tests_unit -v     # tests
```

## Modélisation (partie B)

**Joueurs** : les particules. **Stratégies** : Faucon (exploiter) ou Colombe (explorer).
**État** : p = proportion de faucons = stratégie mixte (p, 1−p) de la population.

| | Faucon | Colombe |
|---|---|---|
| **Faucon** | (V − C)/2 | V |
| **Colombe** | 0 | V/2 |

* **V ∈ [0,1]** (valeur de l'exploitation) : fraction de particules ayant amélioré leur meilleure position à
  l'itération courante, lissée par moyenne mobile exponentielle (coefficient `beta`). Déjà normalisée.
* **C ∈ [0,1]** (coût du conflit Faucon-Faucon) : `1 − diversité relative`, où la diversité est la distance moyenne
  au barycentre, divisée par sa valeur initiale et bornée à 1. Essaim entassé ⇒ exploiter à plusieurs est redondant.
* **Gains espérés** : u_F(p) = p(V−C)/2 + (1−p)V ; u_D(p) = (1−p)V/2 ; u_F − u_D = (V − C·p)/2.
* **Mise à jour** (réplicateur discret) : p ← p + η·p(1−p)(V − C·p)/2, écrêté à [p_min, p_max].
  Équilibre intérieur (ESS) quand C > V : **p\* = V/C** (lien direct avec l'équilibre de Nash mixte du cours).
* **Ce que le jeu modifie** : à chaque itération chaque particule tire son rôle (Faucon avec probabilité p) ;
  le rôle fixe ses paramètres de vitesse : Faucon (w, c1, c2) = (0.4, 1.5, 2.0), Colombe = (0.9, 1.5, 1.5).
* **Pourquoi ce jeu** : le dilemme exploitation/exploration est un conflit d'intérêts où la rentabilité de
  l'exploitation baisse quand beaucoup d'agents la pratiquent au même endroit — exactement la structure Faucon-Colombe,
  dont la solution (stratégie mixte stable) est une proportion, pas un choix tout-ou-rien.

## Protocole

* 9 instances : Sphere-30, Rastrigin-10/30, Rosenbrock-10/30, Ackley-30 ; sac à dos 50 (non corrélé), 100 (faiblement
  corrélé), 200 (fortement corrélé). Budget : 1000×dimension évaluations (continu), 20 000 (sac à dos).
* 30 particules, **30 exécutions indépendantes**, graines 0..29. Même graine ⇒ **même essaim initial** pour tous.
* Algorithmes : PSO-std (constriction de Clerc), PSO-LDW, **PSO-HD**, et deux ablations : PSO-HD-fixe (mêmes rôles,
  p constant = 0.3, *sans jeu*) et PSO-HD-ESS (p = V/C directement).
* Succès : Sphere f<1e-6 ; Rastrigin f<1 ; Rosenbrock f<0.1 ; Ackley f<1e-3 ; sac à dos écart ≤ 1 % de l'optimum.
* Wilcoxon apparié bilatéral, α = 0,05, correction de Holm sur les 36 comparaisons.

### Transparence sur le réglage
Un premier réglage du PSO-HD (p_min = 0,05) était **défaillant** : V s'effondrait, p tombait à p_min et l'essaim
devenait « tout colombes » (état absorbant). Les paramètres actuels viennent d'une recherche aléatoire (`tune.py`,
60 configurations) sur des instances de dimension 20 et un autre sac à dos, graines 1000..1004, distinctes de
l'évaluation. Seul le PSO-HD (et ses ablations) a été réglé ; PSO-std et PSO-LDW utilisent des valeurs de la
littérature : cela peut avantager le PSO-HD.

## Résultats (détails : `results/tables.md`)

Bilan de PSO-HD (victoires / égalités / défaites sur 9 instances, Wilcoxon + Holm) :

| Contre | + | = | − |
|---|---|---|---|
| PSO-std | 5 | 2 | 2 |
| PSO-LDW | 0 | 8 | 1 |
| PSO-HD-fixe (sans jeu) | 0 | 8 | 1 |
| PSO-HD-ESS | 0 | 9 | 0 |

## Discussion honnête

1. **Contre le PSO standard** : gain significatif sur Rastrigin-30, Ackley-30 et les 3 sacs à dos ; perte sur
   Sphere-30 (précision finale) et Rosenbrock-30.
2. **Contre un PSO à inertie décroissante** : aucun gain significatif (0 victoire). Le gain contre PSO-std peut tenir en
   partie au fait que seul le PSO-HD a été réglé (voir « Transparence sur le réglage »).
3. **Le jeu lui-même n'apporte pas de gain mesurable** : PSO-HD ≈ PSO-HD-fixe (8 égalités, 1 défaite). Explication :
   sur les fonctions continues, p tombe à p_min en 10–30 itérations et y reste ~97 % du temps
   (`results/game_dynamics.png`) ; la dynamique sature, donc l'effet vient du **mélange hétérogène de rôles**,
   pas de l'adaptation. La sensibilité confirme : η, β, p_init n'ont pas d'effet net (variations inférieures à
   l'écart-type sur 30 runs), alors que le bruit des colombes (`sigma0`) dégrade fortement les résultats.
4. **Précision finale** : sur Sphere (5,9e-3 contre 1,7e-13) et Ackley (0 % de succès contre 17 %), l'hybride
   n'affine pas assez : au moins 30 % de faucons et des colombes à forte inertie freinent la convergence fine.
5. **Coût** : de +20 % à +80 % de temps de calcul par run selon l'instance (médiane +36 %) : mesure de la diversité et tirage des rôles.
6. **Vitesse de convergence** : sur les sacs à dos, PSO-LDW atteint le seuil de succès bien plus vite
   (≈ 2 800 évaluations contre ≈ 9 600 pour PSO-HD sur KP-100).

**Pistes** : (i) définir V à partir du gain *par stratégie* plutôt que sur tout l'essaim (V dépend de p) ;
(ii) abaisser p_min ou le rendre décroissant avec un contrôle du bruit ; (iii) régler aussi les références
(PSO-std, LDW) avec le même budget de réglage pour une comparaison équitable ; (iv) ajouter une famille TSP (TSPLIB).

## Limites
Un seul budget d'évaluations par instance ; 9 instances ; réglage sur peu de graines (risque de surapprentissage
du réglage) ; pas d'instance TSPLIB.
