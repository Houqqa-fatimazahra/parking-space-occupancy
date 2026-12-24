"""Tests de modele.py sur des vignettes fabriquées : bitume seul, ou voiture schématique."""

import cv2
import numpy as np
import pytest

from parking import config
from parking.caracteristiques import LONGUEUR, vectoriser
from parking.modele import charger_modele, entrainer, predire, sauver_modele

LIBRE, OCCUPEE = config.CLASSES["libre"], config.CLASSES["occupee"]


def fabriquer_vignettes(nombre, graine):
    """Une place libre, une place occupée, et ainsi de suite."""
    alea = np.random.default_rng(graine)
    vignettes = []
    for i in range(nombre):
        vignette = alea.normal(95, 8, (64, 64, 3)).clip(0, 255).astype(np.uint8)
        if i % 2 == OCCUPEE:
            dx, dy = alea.integers(-4, 5, 2).tolist()
            teinte = int(alea.integers(140, 255))
            cv2.rectangle(vignette, (16 + dx, 8 + dy), (48 + dx, 56 + dy), (teinte,) * 3, -1)
            cv2.rectangle(vignette, (20 + dx, 18 + dy), (44 + dx, 26 + dy), (25, 25, 25), -1)
        vignettes.append(vignette)
    return vignettes


def fabriquer(nombre, graine):
    """Renvoie X et y pour des vignettes fabriquées."""
    return vectoriser(fabriquer_vignettes(nombre, graine)), np.arange(nombre) % 2


@pytest.fixture(scope="module")
def modele():
    return entrainer(*fabriquer(40, graine=1))


def test_reconnait_de_nouvelles_vignettes(modele):
    X, y = fabriquer(20, graine=2)
    assert np.array_equal(predire(modele, X), y)


def test_accepte_un_seul_vecteur(modele):
    X, y = fabriquer(2, graine=3)
    assert predire(modele, X[1]).tolist() == [y[1]]


def test_un_score_positif_signifie_occupee(modele):
    X, _ = fabriquer(20, graine=4)
    assert modele.classes_.tolist() == [LIBRE, OCCUPEE]
    assert np.array_equal(modele.decision_function(X) > 0, predire(modele, X) == OCCUPEE)


def test_utilise_les_reglages_de_config(modele):
    svm = modele[-1]
    assert type(svm).__name__ == "LinearSVC"
    assert (svm.C, svm.max_iter) == (config.SVM_C, config.SVM_MAX_ITER)


def test_la_mise_a_l_echelle_vient_des_donnees_d_apprentissage(modele):
    X, _ = fabriquer(40, graine=1)
    predire(modele, fabriquer(6, graine=5)[0] * 10)             # ne doit rien modifier
    assert np.allclose(modele[0].mean_, X.mean(axis=0), atol=1e-5)


def test_deux_entrainements_donnent_le_meme_modele(modele):
    # Aux arrondis près : le calcul parallèle peut changer les dernières décimales.
    assert np.allclose(entrainer(*fabriquer(40, graine=1))[-1].coef_, modele[-1].coef_, atol=1e-6)


def test_refuse_une_seule_classe():
    X, _ = fabriquer(4, graine=1)
    with pytest.raises(ValueError):
        entrainer(X, np.zeros(4, dtype=int))


def test_sauver_puis_charger_conserve_les_decisions(modele, tmp_path):
    chemin = tmp_path / "modeles" / "svm.joblib"
    sauver_modele(modele, chemin)
    X, _ = fabriquer(10, graine=6)
    assert np.array_equal(charger_modele(chemin).decision_function(X), modele.decision_function(X))


def test_charger_signale_un_fichier_absent(tmp_path):
    with pytest.raises(FileNotFoundError, match="Entraîne-le"):
        charger_modele(tmp_path / "absent.joblib")


def test_charger_refuse_un_modele_d_autres_reglages(tmp_path):
    X, y = fabriquer(6, graine=1)
    chemin = tmp_path / "ancien.joblib"
    sauver_modele(entrainer(X[:, : LONGUEUR - 1], y), chemin)
    with pytest.raises(ValueError, match="de nouveau"):
        charger_modele(chemin)
