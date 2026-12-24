"""Tests de reconnaissance.py."""

import cv2
import numpy as np
import pytest

from parking import decoupage, donnees, modele
from parking.reconnaissance import COULEURS, LIBRE, OCCUPEE, Reconnaisseur, ecrire_image
from tests.conftest import MASQUES, creer_scene
from tests.test_modele import fabriquer_vignettes


@pytest.fixture
def reconnaisseur(modele_entraine):
    return Reconnaisseur(modele_entraine, MASQUES)


def test_charger_lit_le_modele_et_les_masques(modele_entraine, tmp_path):
    modele.sauver_modele(modele_entraine, tmp_path / "m.joblib")
    decoupage.sauver_masques(MASQUES, tmp_path / "c.json")
    charge = Reconnaisseur.charger(tmp_path / "m.joblib", tmp_path / "c.json")
    image, _ = creer_scene(3)
    assert charge.classer_parking(image) == Reconnaisseur(modele_entraine, MASQUES).classer_parking(image)


def test_classer_place(reconnaisseur):
    libre, occupee = fabriquer_vignettes(2, graine=8)
    assert reconnaisseur.classer_place(libre).verdict == LIBRE
    assert reconnaisseur.classer_place(occupee).verdict == OCCUPEE


def test_le_verdict_suit_le_signe_du_score(reconnaisseur):
    for decision in reconnaisseur.decider(fabriquer_vignettes(10, graine=9)):
        assert (decision.score > 0) == (decision.verdict == OCCUPEE)


@pytest.mark.parametrize("graine", range(5))
def test_classer_parking_associe_chaque_place_a_son_etat(reconnaisseur, graine):
    image, etats = creer_scene(graine)
    decisions = reconnaisseur.classer_parking(image)
    assert {nom: int(d.verdict == OCCUPEE) for nom, d in decisions.items()} == etats


def test_un_parking_sans_masque_ne_donne_aucune_decision(modele_entraine):
    assert Reconnaisseur(modele_entraine, {}).classer_parking(creer_scene(0)[0]) == {}


def test_annoter_dessine_la_bonne_couleur_sans_modifier_l_original(reconnaisseur):
    image, _ = creer_scene(1)
    copie = image.copy()
    decisions = reconnaisseur.classer_parking(image)
    annotee = reconnaisseur.annoter_parking(image, decisions)
    assert np.array_equal(image, copie)
    assert annotee.shape == image.shape
    for nom, decision in decisions.items():
        x, y = MASQUES[nom][0]
        assert annotee[y + 20, x].tolist() == pytest.approx(COULEURS[decision.verdict], abs=3)


def test_ecrire_puis_lire_une_image_dans_un_dossier_accentue(tmp_path):
    image, _ = creer_scene(1)
    chemin = tmp_path / "résultats" / "annotée.png"
    ecrire_image(image, chemin)
    assert np.array_equal(donnees.lire_image(chemin), image)


def test_annoter_video(reconnaisseur, tmp_path):
    source, sortie = tmp_path / "source.avi", tmp_path / "sortie" / "annotee.mp4"
    image, _ = creer_scene(2)
    video = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, image.shape[1::-1])
    for _ in range(3):
        video.write(image)
    video.release()

    assert reconnaisseur.annoter_video(source, sortie) == 3
    resultat = cv2.VideoCapture(str(sortie))
    assert resultat.get(cv2.CAP_PROP_FRAME_COUNT) == 3
    assert resultat.read()[1].shape == image.shape


def test_annoter_video_signale_un_fichier_illisible(reconnaisseur, tmp_path):
    (tmp_path / "faux.mp4").write_bytes(b"pas une video")
    with pytest.raises(ValueError, match="illisible"):
        reconnaisseur.annoter_video(tmp_path / "faux.mp4", tmp_path / "s.mp4")
