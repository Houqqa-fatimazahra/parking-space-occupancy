"""Tests de pretraitement.py."""

import numpy as np
import pytest

from parking import config
from parking.pretraitement import pretraiter


@pytest.fixture
def vignette():
    return np.random.default_rng(0).integers(60, 160, (90, 50, 3), dtype=np.uint8)


def test_format_de_sortie(vignette):
    gris = pretraiter(vignette)
    assert gris.shape == (config.TAILLE[1], config.TAILLE[0])
    assert gris.dtype == np.uint8


def test_taille_est_largeur_puis_hauteur(vignette):
    assert pretraiter(vignette, (30, 60)).shape == (60, 30)


def test_le_contraste_occupe_toute_la_plage(vignette):
    gris = pretraiter(vignette)
    assert (gris.min(), gris.max()) == (0, 255)


def test_un_eclaircissement_uniforme_est_compense(vignette):
    # Sans redimensionnement, pour ne pas mesurer les arrondis de l'interpolation.
    taille = (vignette.shape[1], vignette.shape[0])
    assert np.array_equal(pretraiter(vignette, taille), pretraiter(vignette + 40, taille))


def test_une_vignette_unie_ne_provoque_pas_d_erreur():
    assert not pretraiter(np.full((64, 64, 3), 120, np.uint8)).any()


def test_l_entree_n_est_pas_modifiee(vignette):
    copie = vignette.copy()
    pretraiter(vignette)
    assert np.array_equal(vignette, copie)
