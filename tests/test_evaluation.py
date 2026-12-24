"""Tests de evaluation.py."""

import json

import numpy as np
import pytest

# tester_robustesse passe par le module : importée, pytest la prendrait pour un test.
from parking import evaluation
from parking.caracteristiques import vectoriser
from parking.evaluation import DIFFICULTES, evaluer, sauver_resultats
from parking.modele import predire
from tests.test_modele import fabriquer_vignettes


def test_mesures_calculees_a_la_main():
    # 3 VN, 1 FP, 2 FN, 4 VP
    vrai = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    predit = np.array([0, 0, 0, 1, 0, 0, 1, 1, 1, 1])
    mesures = evaluer(vrai, predit)
    assert mesures["matrice_confusion"] == {"VN": 3, "FP": 1, "FN": 2, "VP": 4}
    assert mesures["places"] == 10
    assert mesures["accuracy"] == pytest.approx(7 / 10)
    assert mesures["precision"] == pytest.approx(4 / 5)
    assert mesures["rappel"] == pytest.approx(4 / 6)
    assert mesures["f1"] == pytest.approx(8 / 11)


def test_une_seule_classe_garde_une_matrice_complete():
    mesures = evaluer(np.zeros(3, int), np.zeros(3, int))
    assert mesures["matrice_confusion"] == {"VN": 3, "FP": 0, "FN": 0, "VP": 0}
    assert mesures["accuracy"] == 1
    assert mesures["precision"] == mesures["rappel"] == mesures["f1"] == 0


@pytest.mark.parametrize("modifier", DIFFICULTES.values(), ids=DIFFICULTES)
def test_une_difficulte_garde_le_format_et_l_original(modifier):
    image = fabriquer_vignettes(2, graine=1)[1]
    copie = image.copy()
    modifiee = modifier(image)
    assert modifiee.shape == image.shape and modifiee.dtype == image.dtype
    assert np.array_equal(image, copie) and not np.array_equal(modifiee, image)


def test_robustesse_est_une_part_de_decisions(modele_entraine, monkeypatch):
    vignettes = fabriquer_vignettes(8, graine=2)
    y = predire(modele_entraine, vectoriser(vignettes))
    parts = evaluation.tester_robustesse(modele_entraine, vignettes, y)
    assert parts.keys() == DIFFICULTES.keys()
    assert all(0 <= part <= 1 for part in parts.values())
    monkeypatch.setitem(DIFFICULTES, "aucune", lambda image: image)
    assert evaluation.tester_robustesse(modele_entraine, vignettes, y)["aucune"] == 0


def test_sauver_resultats(tmp_path):
    chemin = tmp_path / "resultats" / "mesures.json"
    resultats = {"mesures": evaluer(np.array([0, 1]), np.array([0, 1])), "note": "été"}
    sauver_resultats(resultats, chemin)
    texte = chemin.read_text(encoding="utf-8")
    assert json.loads(texte) == resultats
    assert "été" in texte
