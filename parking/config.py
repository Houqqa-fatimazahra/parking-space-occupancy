"""Réglages du projet, réunis à un seul endroit.

Ce module ne contient que des constantes : aucun calcul, aucune lecture de
fichier. Les autres modules les utilisent comme valeurs par défaut.

Les nombres sont des choix de départ, sauf C, réglé sur la validation. Ceux des
étapes 4 à 7 sont identiques aux exemples de la présentation interactive.
"""

from pathlib import Path

# --- Dossiers ---------------------------------------------------------------
RACINE = Path(__file__).resolve().parent.parent
DOSSIER_PKLOT = RACINE / "donnees" / "PKLot"
DOSSIER_MASQUES = RACINE / "masques"
DOSSIER_MODELES = RACINE / "modeles"
DOSSIER_RESULTATS = RACINE / "resultats"

# --- Étape 1 : données ------------------------------------------------------
CLASSES = {"libre": 0, "occupee": 1}

# Séparation apprentissage / validation / test.
#   "jour"  : toutes les images d'une même journée restent dans le même ensemble.
#   "image" : tirage au hasard image par image. Plus simple, mais trompeur : deux
#             images prises à quelques minutes d'écart sont presque identiques.
SEPARATION_PAR = "jour"
PART_VALIDATION = 0.15          # part des journées (ou des images)
PART_TEST = 0.20                # le reste sert à l'apprentissage
GRAINE = 0                      # même graine = même séparation

# Nombre maximal d'images de parking par ensemble (None = toutes). Chaque image
# contient plusieurs dizaines de places : cette limite protège la mémoire.
MAX_IMAGES = {"apprentissage": 1000, "validation": 250, "test": 500}

# --- Étape 2 : découpage ----------------------------------------------------
# Écart maximal, en pixels, entre un masque et la place annotée. Au-delà, la
# caméra a bougé : il lui faut un autre jeu de masques.
TOLERANCE_MASQUES = 5.0

# --- Étape 4 : prétraitement ------------------------------------------------
TAILLE = (64, 64)               # largeur, hauteur d'une vignette, en pixels

# --- Étape 6 : HOG ----------------------------------------------------------
HOG_BLOC = (16, 16)
HOG_DECALAGE = (8, 8)
HOG_CELLULE = (8, 8)
HOG_DIRECTIONS = 9

# --- Étapes 7 et 8 : SVM linéaire -------------------------------------------
SVM_C = 0.0003                  # choisi sur la validation (voir README)
SVM_MAX_ITER = 10_000
