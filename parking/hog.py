"""Étape 6 : décrire la forme avec les histogrammes de gradients orientés (HOG).

La vignette est divisée en cellules. Dans chacune, on compte les directions de
changement de luminosité, puis on normalise par blocs de cellules.
"""

import cv2
import numpy as np

from parking import config

_descripteur = cv2.HOGDescriptor(
    config.TAILLE, config.HOG_BLOC, config.HOG_DECALAGE, config.HOG_CELLULE, config.HOG_DIRECTIONS
)
LONGUEUR = _descripteur.getDescriptorSize()


def extraire_hog(gris: np.ndarray) -> np.ndarray:
    """Vecteur HOG d'une vignette prétraitée, de longueur fixe (LONGUEUR)."""
    largeur, hauteur = config.TAILLE
    if gris.shape != (hauteur, largeur):
        # Sur une image plus grande, OpenCV renverrait plusieurs vecteurs bout à bout.
        raise ValueError(f"Vignette de forme {gris.shape}, attendu : {(hauteur, largeur)}")
    return _descripteur.compute(gris).ravel()
