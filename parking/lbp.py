"""Étape 5 : décrire la texture avec les motifs binaires locaux (LBP).

Chaque pixel est comparé à ses huit voisins. Les huit réponses 0 ou 1 forment
un code entre 0 et 255 ; l'histogramme des codes décrit la texture.
"""

import numpy as np

# Huit voisins (dy, dx), dans le sens horaire depuis le coin haut-gauche.
# Le voisin numéro i a le poids 2 puissance i.
VOISINS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
NOMBRE_CODES = 2 ** len(VOISINS)


def codes_lbp(gris: np.ndarray) -> np.ndarray:
    """Code LBP de chaque pixel. Le bord, qui n'a pas huit voisins, est ignoré."""
    hauteur, largeur = gris.shape
    centre = gris[1:-1, 1:-1]
    codes = np.zeros(centre.shape, dtype=np.uint8)
    for i, (dy, dx) in enumerate(VOISINS):
        voisin = gris[1 + dy : hauteur - 1 + dy, 1 + dx : largeur - 1 + dx]
        codes |= (voisin >= centre).astype(np.uint8) << i
    return codes


def extraire_lbp(gris: np.ndarray) -> np.ndarray:
    """Histogramme des 256 codes, normalisé pour que sa somme vaille 1."""
    codes = codes_lbp(gris)
    histogramme = np.bincount(codes.ravel(), minlength=NOMBRE_CODES)
    return histogramme.astype(np.float32) / codes.size
