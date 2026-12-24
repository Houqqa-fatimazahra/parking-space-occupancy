"""Tests de hog.py."""

import numpy as np
import pytest

from parking import config
from parking.hog import LONGUEUR, extraire_hog

LARGEUR, HAUTEUR = config.TAILLE


def test_longueur_conforme_aux_reglages():
    blocs = [(t - b) // d + 1 for t, b, d in zip(config.TAILLE, config.HOG_BLOC, config.HOG_DECALAGE)]
    cellules = [b // c for b, c in zip(config.HOG_BLOC, config.HOG_CELLULE)]
    assert LONGUEUR == np.prod(blocs) * np.prod(cellules) * config.HOG_DIRECTIONS


def test_format_de_sortie():
    vecteur = extraire_hog(np.random.default_rng(0).integers(0, 256, (HAUTEUR, LARGEUR), np.uint8))
    assert vecteur.shape == (LONGUEUR,)
    assert vecteur.dtype == np.float32
    assert np.isfinite(vecteur).all()


def test_une_surface_unie_n_a_aucun_contour():
    assert not extraire_hog(np.full((HAUTEUR, LARGEUR), 90, np.uint8)).any()


def test_la_direction_du_contour_est_reconnue():
    """Un bord vertical donne un gradient horizontal (0°), un bord horizontal 90°."""
    bord_vertical = np.zeros((HAUTEUR, LARGEUR), np.uint8)
    bord_vertical[:, LARGEUR // 2 + 4 :] = 255
    bord_horizontal = np.zeros((HAUTEUR, LARGEUR), np.uint8)
    bord_horizontal[HAUTEUR // 2 + 4 :] = 255

    def total_par_direction(gris):
        return extraire_hog(gris).reshape(-1, config.HOG_DIRECTIONS).sum(axis=0)

    n = config.HOG_DIRECTIONS
    assert total_par_direction(bord_vertical).argmax() in (0, n - 1)
    assert total_par_direction(bord_horizontal).argmax() == n // 2


def test_refuse_une_vignette_de_mauvaise_taille():
    with pytest.raises(ValueError, match="attendu"):
        extraire_hog(np.zeros((HAUTEUR * 2, LARGEUR), np.uint8))
