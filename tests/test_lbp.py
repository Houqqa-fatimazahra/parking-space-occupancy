"""Tests de lbp.py."""

import numpy as np
import pytest

from parking.lbp import NOMBRE_CODES, VOISINS, codes_lbp, extraire_lbp


@pytest.fixture
def gris():
    return np.random.default_rng(0).integers(0, 200, (20, 16), dtype=np.uint8)


def test_exemple_de_la_presentation():
    exemple = np.array([[52, 60, 71], [48, 58, 90], [40, 55, 83]], dtype=np.uint8)
    assert codes_lbp(exemple).tolist() == [[30]]


def test_codes_conformes_a_la_definition(gris):
    """Comparaison avec un calcul pixel par pixel, écrit directement depuis la formule."""
    attendu = [
        [sum(2**i for i, (dy, dx) in enumerate(VOISINS) if gris[y + dy, x + dx] >= gris[y, x])
         for x in range(1, gris.shape[1] - 1)]
        for y in range(1, gris.shape[0] - 1)
    ]
    assert codes_lbp(gris).tolist() == attendu


def test_une_surface_unie_donne_le_code_255():
    assert (codes_lbp(np.full((8, 8), 90, np.uint8)) == 255).all()


def test_un_eclaircissement_uniforme_ne_change_pas_les_codes(gris):
    assert np.array_equal(codes_lbp(gris), codes_lbp(gris + 50))


def test_histogramme_normalise(gris):
    vecteur = extraire_lbp(gris)
    assert vecteur.shape == (NOMBRE_CODES,)
    assert vecteur.dtype == np.float32
    assert vecteur.sum() == pytest.approx(1)
    assert vecteur[codes_lbp(gris)[0, 0]] > 0
