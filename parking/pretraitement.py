"""Étape 4 : mettre toutes les vignettes au même format.

Niveaux de gris, taille commune, contraste étiré entre 0 et 255. La même
fonction sert à l'apprentissage et à la reconnaissance.
"""

import cv2
import numpy as np

from parking import config


def pretraiter(vignette: np.ndarray, taille: tuple[int, int] = config.TAILLE) -> np.ndarray:
    """Vignette couleur (B, V, R) -> niveaux de gris, taille fixe, contraste étiré."""
    gris = cv2.cvtColor(vignette, cv2.COLOR_BGR2GRAY)
    gris = cv2.resize(gris, taille, interpolation=cv2.INTER_AREA)
    return cv2.normalize(
        gris, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U
    )
