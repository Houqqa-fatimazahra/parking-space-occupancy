"""Tests de decoupage.py."""

import itertools

import numpy as np
import pytest

from parking import config, decoupage, donnees
from parking.donnees import Place
from tests.test_donnees import ajouter_image

DROIT = [[10, 10], [50, 10], [50, 90], [10, 90]]
PENCHE = [[769, 451], [849, 534], [789, 586], [701, 489]]       # forme d'une place inclinée


# --- ordonner_coins ---
@pytest.mark.parametrize("ordre", list(itertools.permutations(range(4))))
def test_ordonner_ne_depend_pas_de_l_ordre_d_entree(ordre):
    assert decoupage.ordonner_coins([DROIT[i] for i in ordre]) == DROIT


@pytest.mark.parametrize("coins", [DROIT, PENCHE])
def test_ordonner_tourne_toujours_dans_le_sens_horaire(coins):
    x, y = np.array(decoupage.ordonner_coins(coins[::-1])).T
    aire_signee = np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) / 2
    assert aire_signee > 0                                      # horaire, car y descend


def test_ordonner_refuse_un_mauvais_nombre_de_coins():
    with pytest.raises(ValueError, match="quatre coins"):
        decoupage.ordonner_coins(DROIT[:3])


# --- masques ---
def test_creer_masques_complete_les_places_absentes_d_une_image():
    presque = [[x + 2, y] for x, y in DROIT]
    positions, numeros = decoupage.creer_masques(
        [[Place("1", DROIT, 0)], [Place("1", presque, 1), Place("2", PENCHE, 0)]]
    )
    assert numeros == [0, 0]
    assert positions[0]["1"] == DROIT                           # première position gardée
    assert set(positions[0]) == {"1", "2"}


def test_creer_masques_separe_les_positions_d_une_camera_deplacee():
    """Cas réel de UFPR04 : la caméra bouge, puis peut revenir."""
    decale = [[x + 87, y] for x, y in DROIT]
    images = [[Place("1", coins, 0)] for coins in (DROIT, decale, DROIT)]
    positions, numeros = decoupage.creer_masques([images[0], [], *images[1:]])
    assert positions == [{"1": DROIT}, {"1": decale}]
    assert numeros == [0, None, 1, 0]


def test_choisir_position():
    decale = [[x + 87, y] for x, y in DROIT]
    positions = [{"1": DROIT}, {"1": decale}]
    assert decoupage.choisir_position(positions, [Place("1", decale, 0)]) == 1
    assert decoupage.choisir_position(positions, [Place("1", PENCHE, 0)]) is None
    assert decoupage.choisir_position([], [Place("1", DROIT, 0)]) is None


def test_ecart_masques_mesure_un_deplacement_de_camera():
    masques = {"1": DROIT}
    assert decoupage.ecart_masques(masques, [Place("1", DROIT[::-1], 0)]) == 0
    assert decoupage.ecart_masques(masques, [Place("1", [[x + 3, y + 4] for x, y in DROIT], 0)]) == 5
    assert decoupage.ecart_masques(masques, [Place("inconnue", PENCHE, 0)]) == np.inf


def test_sauver_puis_charger_toutes_les_positions(tmp_path):
    positions = [{"1": DROIT, "2": PENCHE}, {"1": PENCHE}]
    for numero, masques in enumerate(positions):
        decoupage.sauver_masques(masques, decoupage.chemin_masques("CAM", tmp_path / "m", numero))
    assert {chemin.name for chemin in (tmp_path / "m").iterdir()} == {"CAM.json", "CAM-2.json"}
    assert decoupage.charger_positions("CAM", tmp_path / "m") == positions


# --- decouper ---
def test_decouper_extrait_exactement_la_place():
    image = np.zeros((100, 100, 3), np.uint8)
    image[10:91, 10:51] = 200
    vignette = decoupage.decouper_place(image, DROIT)
    assert vignette.shape == (config.TAILLE[1], config.TAILLE[0], 3)
    assert (vignette == 200).all()


def test_decouper_garde_l_orientation():
    """Chaque coin de la vignette vient du bon coin de la place."""
    image = np.zeros((100, 100), np.uint8)
    for valeur, (x, y) in zip((50, 100, 150, 200), DROIT):
        image[y - 5:y + 6, x - 5:x + 6] = valeur
    v = decoupage.decouper_place(image, DROIT)
    assert [v[0, 0], v[0, -1], v[-1, -1], v[-1, 0]] == [50, 100, 150, 200]


def test_decouper_respecte_largeur_puis_hauteur():
    assert decoupage.decouper_place(np.zeros((100, 100), np.uint8), DROIT, (30, 60)).shape == (60, 30)


def test_decouper_refuse_un_masque_hors_de_l_image():
    with pytest.raises(ValueError, match="hors de l'image"):
        decoupage.decouper_place(np.zeros((100, 100), np.uint8), PENCHE)


def test_decouper_parking_s_accorde_avec_donnees(tmp_path):
    """Étapes 1 et 2 enchaînées : photo + XML -> masques -> vignettes étiquetées."""
    ajouter_image(tmp_path, "UFPR04", "Sunny", "2012-12-01", "08_00_00")
    images = donnees.lister_images(tmp_path)
    (masques,), _ = decoupage.creer_masques([donnees.lire_places(images[0].annotation)])
    vignettes, y = donnees.charger_vignettes(
        images, lambda image, _: decoupage.decouper_parking(image, masques)
    )
    assert y.tolist() == [0, 1]
    assert {v.shape for v in vignettes} == {(config.TAILLE[1], config.TAILLE[0], 3)}
