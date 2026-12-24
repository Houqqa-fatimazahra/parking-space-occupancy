"""Tests de caracteristiques.py."""

import numpy as np
import pytest

from parking import caracteristiques, hog, lbp
from parking.caracteristiques import LONGUEUR, extraire_caracteristiques, vectoriser
from parking.pretraitement import pretraiter


@pytest.fixture
def vignettes():
    return list(np.random.default_rng(0).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8))


def test_le_vecteur_contient_lbp_puis_hog(vignettes):
    gris = pretraiter(vignettes[0])
    vecteur = extraire_caracteristiques(gris)
    assert vecteur.shape == (LONGUEUR,)
    assert vecteur.dtype == np.float32
    assert np.array_equal(vecteur[: lbp.NOMBRE_CODES], lbp.extraire_lbp(gris))
    assert np.array_equal(vecteur[lbp.NOMBRE_CODES :], hog.extraire_hog(gris))


def test_vectoriser_donne_une_ligne_par_vignette_dans_l_ordre(vignettes):
    X = vectoriser(vignettes)
    assert X.shape == (3, LONGUEUR)
    assert X.dtype == np.float32
    for ligne, vignette in zip(X, vignettes):
        assert np.array_equal(ligne, extraire_caracteristiques(pretraiter(vignette)))


def test_vectoriser_accepte_une_liste_vide():
    assert vectoriser([]).shape == (0, LONGUEUR)


def test_chaque_calcul_est_fait_une_seule_fois_par_vignette(vignettes, monkeypatch):
    appels = []

    def espionner(module, nom):
        origine = getattr(module, nom)
        monkeypatch.setattr(module, nom, lambda *a: appels.append(nom) or origine(*a))

    espionner(caracteristiques, "pretraiter")
    espionner(lbp, "extraire_lbp")
    espionner(hog, "extraire_hog")
    vectoriser(vignettes)
    assert appels == ["pretraiter", "extraire_lbp", "extraire_hog"] * len(vignettes)
