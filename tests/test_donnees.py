"""Tests de donnees.py sur un mini-PKLot fabriqué dans un dossier temporaire."""

import cv2
import numpy as np
import pytest

from parking import config, donnees

CONTOUR = '<contour><point x="10" y="10"/><point x="30" y="10"/><point x="32" y="50"/><point x="12" y="50"/></contour>'


def ecrire_annotation(chemin, espaces):
    chemin.write_text(f'<?xml version="1.0"?><parking id="t">{espaces}</parking>', encoding="utf-8")


def ajouter_image(racine, camera, meteo, jour, heure):
    dossier = racine / camera / meteo / jour
    dossier.mkdir(parents=True, exist_ok=True)
    base = dossier / f"{jour}_{heure}"
    _, octets = cv2.imencode(".jpg", np.full((60, 80, 3), 90, np.uint8))
    base.with_suffix(".jpg").write_bytes(octets.tobytes())
    ecrire_annotation(
        base.with_suffix(".xml"),
        f'<space id="1" occupied="0">{CONTOUR}</space><space id="2" occupied="1">{CONTOUR}</space>',
    )
    return base


@pytest.fixture
def pklot(tmp_path):
    """Dix journées, quatre images par journée, deux caméras. Le dossier a un accent."""
    racine = tmp_path / "données"
    for j in range(1, 11):
        for camera in ("UFPR04", "PUCPR"):
            for heure in ("08_00_00", "08_05_00"):
                ajouter_image(racine, camera, "Sunny" if j % 2 else "Rainy", f"2012-12-{j:02}", heure)
    return racine


def decouper(image, annotee):
    return {"1": image[:20, :20], "2": image[:30, :30]}


# --- lister_images ---
def test_lister_lit_camera_meteo_et_jour_dans_le_chemin(pklot):
    images = donnees.lister_images(pklot)
    assert len(images) == 40
    premiere = images[0]
    assert (premiere.camera, premiere.meteo, premiere.jour) == ("PUCPR", "Rainy", "2012-12-02")
    assert premiere.image.stem == premiere.annotation.stem


def test_lister_prend_la_date_de_la_photo_et_non_du_dossier(tmp_path):
    """Cas réel : PKLot range des photos du 2012-10-16 dans le dossier 2012-09-16."""
    base = ajouter_image(tmp_path, "PUCPR", "Cloudy", "2012-09-16", "08_00_00")
    for extension in (".jpg", ".xml"):
        base.with_suffix(extension).rename(base.with_name(f"2012-10-16_08_00_00{extension}"))
    assert donnees.lister_images(tmp_path)[0].jour == "2012-10-16"


def test_lister_ignore_une_annotation_sans_image(pklot):
    next(pklot.rglob("*.jpg")).unlink()
    assert len(donnees.lister_images(pklot)) == 39


def test_lister_signale_un_dossier_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        donnees.lister_images(tmp_path / "absent")


def test_lister_signale_un_dossier_sans_xml(tmp_path):
    with pytest.raises(ValueError, match="version originale"):
        donnees.lister_images(tmp_path)


def test_lister_signale_une_arborescence_inattendue(tmp_path):
    ajouter_image(tmp_path, "UFPR04", "Sunny", "train", "08_00_00")
    with pytest.raises(ValueError, match="Arborescence inattendue"):
        donnees.lister_images(tmp_path)


# --- lire_places ---
def test_lire_places_renvoie_coins_et_etiquettes(pklot):
    libre, occupee = donnees.lire_places(next(pklot.rglob("*.xml")))
    assert libre.etiquette == config.CLASSES["libre"]
    assert occupee.etiquette == config.CLASSES["occupee"]
    assert libre.coins == ((10, 10), (30, 10), (32, 50), (12, 50))


def test_lire_places_ignore_etat_inconnu_et_contour_incomplet(tmp_path):
    xml = tmp_path / "a.xml"
    ecrire_annotation(
        xml,
        f'<space id="1">{CONTOUR}</space>'
        '<space id="2" occupied="1"><contour><point x="1" y="1"/></contour></space>'
        f'<space id="3" occupied="1">{CONTOUR}</space>',
    )
    assert [place.identifiant for place in donnees.lire_places(xml)] == ["3"]


def test_lire_places_accepte_les_points_en_majuscule(tmp_path):
    """Une partie des vrais XML de PKLot écrit <Point> au lieu de <point>."""
    xml = tmp_path / "a.xml"
    ecrire_annotation(xml, f'<space id="1" occupied="1">{CONTOUR.replace("<point", "<Point")}</space>')
    assert len(donnees.lire_places(xml)[0].coins) == 4


# --- separer ---
@pytest.mark.parametrize("par", ["jour", "image"])
def test_separer_repartit_chaque_image_une_seule_fois(pklot, par):
    images = donnees.lister_images(pklot)
    ensembles = donnees.separer(images, par=par, part_validation=0.2, part_test=0.2)
    assert {nom: len(e) for nom, e in ensembles.items()} == {
        "apprentissage": 24, "validation": 8, "test": 8,
    }
    assert sorted(i.image for e in ensembles.values() for i in e) == [i.image for i in images]


def test_separer_par_jour_ne_partage_aucune_journee(pklot):
    ensembles = donnees.separer(donnees.lister_images(pklot), par="jour")
    jours = [{i.jour for i in e} for e in ensembles.values()]
    assert sum(map(len, jours)) == len(set.union(*jours)) == 10


def test_separer_depend_seulement_de_la_graine(pklot):
    images = donnees.lister_images(pklot)
    assert donnees.separer(images, graine=1) == donnees.separer(images, graine=1)
    assert donnees.separer(images, graine=1) != donnees.separer(images, graine=2)


@pytest.mark.parametrize("reglage", [{"par": "mois"}, {"part_test": 0.9}, {"part_validation": 0}])
def test_separer_refuse_un_reglage_invalide(pklot, reglage):
    with pytest.raises(ValueError):
        donnees.separer(donnees.lister_images(pklot), **reglage)


def test_separer_refuse_trop_peu_de_journees(pklot):
    with pytest.raises(ValueError, match="au moins 3"):
        donnees.separer(donnees.lister_images(pklot)[:2])


# --- limiter ---
def test_limiter(pklot):
    images = donnees.lister_images(pklot)
    choisies = donnees.limiter(images, 5)
    assert len(set(choisies)) == 5
    assert choisies == [i for i in images if i in choisies] == donnees.limiter(images, 5)
    assert donnees.limiter(images, None) == donnees.limiter(images, 999) == images


# --- charger_vignettes ---
def test_charger_associe_chaque_vignette_a_son_etiquette(pklot):
    vignettes, y = donnees.charger_vignettes(donnees.lister_images(pklot)[:3], decouper)
    assert y.tolist() == [0, 1] * 3
    assert [v.shape[0] for v in vignettes] == [20, 30] * 3


def test_charger_transmet_l_annotation_et_ignore_les_places_non_decoupees(pklot):
    cameras = []

    def une_seule(image, annotee):
        cameras.append(annotee.camera)
        return {"2": image}

    images = donnees.lister_images(pklot)
    _, y = donnees.charger_vignettes([images[0], images[-1]], une_seule)
    assert y.tolist() == [1, 1]
    assert cameras == ["PUCPR", "UFPR04"]


@pytest.mark.parametrize("contenu", [b"", b"pas une image"])
def test_charger_ignore_une_image_illisible(pklot, contenu):
    images = donnees.lister_images(pklot)[:2]
    images[0].image.write_bytes(contenu)
    assert len(donnees.charger_vignettes(images, decouper)[0]) == 2


# --- resumer ---
def test_resumer(pklot):
    assert donnees.resumer(donnees.lister_images(pklot)) == {
        "images": 40, "jours": 10,
        "cameras": {"PUCPR": 20, "UFPR04": 20},
        "meteo": {"Rainy": 20, "Sunny": 20},
    }
