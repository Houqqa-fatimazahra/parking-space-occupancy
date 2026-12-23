"""Étape 7 (première partie) : réunir texture et forme dans un seul vecteur.

`vectoriser` est le seul chemin entre des vignettes découpées et le modèle.
L'apprentissage, l'évaluation et la reconnaissance l'utilisent tous : les
calculs sont donc toujours identiques, et dans le même ordre.
"""

from collections.abc import Sequence

import numpy as np

from parking import hog, lbp
from parking.pretraitement import pretraiter

LONGUEUR = lbp.NOMBRE_CODES + hog.LONGUEUR


def extraire_caracteristiques(gris: np.ndarray) -> np.ndarray:
    """Vignette prétraitée -> vecteur LBP suivi du vecteur HOG."""
    return np.concatenate([lbp.extraire_lbp(gris), hog.extraire_hog(gris)])


def vectoriser(vignettes: Sequence[np.ndarray]) -> np.ndarray:
    """Vignettes couleur découpées -> tableau X, une ligne par vignette."""
    X = np.empty((len(vignettes), LONGUEUR), dtype=np.float32)
    for ligne, vignette in zip(X, vignettes):
        ligne[:] = extraire_caracteristiques(pretraiter(vignette))
    return X
