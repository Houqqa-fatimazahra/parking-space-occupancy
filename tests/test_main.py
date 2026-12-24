"""Test de bout en bout de la ligne de commande, sur un mini-PKLot fabriqué."""

import json

import cv2
import numpy as np
import pytest

import main
from parking import config, donnees
from parking.reconnaissance import ecrire_image
from tests.conftest import MASQUES, creer_scene

ESPACE = '<space id="{nom}" occupied="{etat}"><contour>{points}</contour></space>'


@pytest.fixture
def projet(tmp_path):
    """Dix journées de deux images pour une caméra, et les options de dossiers."""
    for i in range(20):
        jour = f"2012-12-{i // 2 + 1:02}"
        base = tmp_path / "pklot" / "CAM" / "Sunny" / jour / f"{jour}_0{i % 2}_00_00"
        image, etats = creer_scene(i)
        ecrire_image(image, base.with_suffix(".jpg"))
        espaces = "".join(
            ESPACE.format(nom=nom, etat=etats[nom],
                          points="".join(f'<point x="{x}" y="{y}"/>' for x, y in coins))
            for nom, coins in MASQUES.items()
        )
        base.with_suffix(".xml").write_text(f"<parking>{espaces}</parking>", encoding="utf-8")
    return tmp_path


def lancer(projet, *arguments):
    main.main([
        *map(str, arguments),
        "--pklot", str(projet / "pklot"), "--masques", str(projet / "masques"),
        "--modele", str(projet / "svm.joblib"), "--resultats", str(projet / "resultats"),
    ])


def test_les_quatre_commandes_s_enchainent(projet, capsys):
    lancer(projet, "masques")
    assert "CAM : 4 places, 20 images du 2012-12-01 au 2012-12-10" in capsys.readouterr().out
    lancer(projet, "entrainer")
    assert (projet / "svm.joblib").is_file()

    lancer(projet, "evaluer")
    resultats = json.loads((projet / "resultats" / "mesures_test.json").read_text(encoding="utf-8"))
    assert resultats["donnees"]["images"] == 4                  # 20 % de dix journées
    assert resultats["mesures"]["places"] == 16
    assert resultats["mesures"]["accuracy"] > 0.9               # vignettes fabriquées, faciles
    assert resultats["separation_par"] == config.SEPARATION_PAR
    lancer(projet, "evaluer", "--ensemble", "validation")
    assert (projet / "resultats" / "mesures_validation.json").is_file()

    photo = projet / "photo.jpg"
    image, _ = creer_scene(99)
    ecrire_image(image, photo)
    capsys.readouterr()
    lancer(projet, "predire", photo, "--camera", "CAM")
    assert "2 places libres, 2 occupées" in capsys.readouterr().out
    assert donnees.lire_image(projet / "resultats" / "photo_annotee.jpg").shape == image.shape

    film = projet / "film.avi"
    video = cv2.VideoWriter(str(film), cv2.VideoWriter_fourcc(*"MJPG"), 10, image.shape[1::-1])
    video.write(image)
    video.release()
    lancer(projet, "predire", film, "--camera", "CAM")
    assert "1 images traitées" in capsys.readouterr().out
    assert (projet / "resultats" / "film_annotee.mp4").is_file()


def deplacer_camera(projet, jour, decalage):
    """Décale les annotations et les pixels d'une journée, comme une caméra déplacée."""
    for xml in (projet / "pklot").rglob(f"{jour}_*.xml"):
        texte = xml.read_text(encoding="utf-8")
        for y in (103, 40):
            texte = texte.replace(f'y="{y}"', f'y="{y + decalage}"')
        xml.write_text(texte, encoding="utf-8")
        photo = xml.with_suffix(".jpg")
        ecrire_image(np.roll(donnees.lire_image(photo), decalage, axis=0), photo)


def test_une_camera_deplacee_a_un_fichier_de_masques_par_position(projet, capsys):
    for jour in range(6, 11):
        deplacer_camera(projet, f"2012-12-{jour:02}", 30)
    lancer(projet, "masques")
    sortie = capsys.readouterr().out
    assert "CAM : 4 places, 10 images du 2012-12-01 au 2012-12-05" in sortie
    assert "CAM-2 : 4 places, 10 images du 2012-12-06 au 2012-12-10" in sortie
    lancer(projet, "entrainer")
    lancer(projet, "evaluer")
    sortie = capsys.readouterr().out
    assert "écartées" not in sortie
    resultats = json.loads((projet / "resultats" / "mesures_test.json").read_text(encoding="utf-8"))
    assert resultats["mesures"]["accuracy"] > 0.9               # aucune place mal découpée


def test_une_image_sans_masque_correspondant_est_ecartee(projet, capsys):
    lancer(projet, "masques")
    for jour in range(1, 11):
        deplacer_camera(projet, f"2012-12-{jour:02}", 30)
    with pytest.raises(SystemExit, match="Aucune place étiquetée"):
        lancer(projet, "entrainer")
    assert "images écartées" in capsys.readouterr().out


@pytest.mark.parametrize("arguments, message", [
    (["entrainer"], "Ordre des commandes"),                     # masques pas encore créés
    (["evaluer"], "Modèle introuvable"),
    (["predire", "absente.jpg", "--camera", "CAM"], "Fichier introuvable"),
])
def test_les_erreurs_sont_expliquees(projet, arguments, message):
    with pytest.raises(SystemExit, match=message):
        lancer(projet, *arguments)
