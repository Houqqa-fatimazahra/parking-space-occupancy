"""Étape 1 : lire le dataset PKLot et séparer les exemples.

Seul ce module connaît le format de PKLot. La version originale est attendue :

    <caméra>/<météo>/<AAAA-MM-JJ>/<AAAA-MM-JJ_HH_MM_SS>.jpg
    <caméra>/<météo>/<AAAA-MM-JJ>/<AAAA-MM-JJ_HH_MM_SS>.xml

Chaque XML décrit les places visibles sur l'image de même nom :

    <space id="1" occupied="0">
        <contour><point x="..." y="..."/> (quatre points) </contour>
    </space>

Enchaînement habituel :

    images = lister_images()
    ensembles = separer(images)
    vignettes, y = charger_vignettes(limiter(ensembles["test"], 200), decouper)
"""

import logging
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from parking import config

journal = logging.getLogger(__name__)

ENSEMBLES = ("apprentissage", "validation", "test")
_ETAT_VERS_CLASSE = {"0": config.CLASSES["libre"], "1": config.CLASSES["occupee"]}
_JOUR = re.compile(r"\d{4}-\d{2}-\d{2}(?=_)")

@dataclass(frozen=True)
class ImageAnnotee:
    """Une photo de parking et l'emplacement de ses annotations."""

    image: Path
    annotation: Path
    camera: str
    meteo: str
    jour: str


@dataclass(frozen=True)
class Place:
    """Une place annotée : ses quatre coins, dans l'ordre du fichier, et sa classe."""

    identifiant: str
    coins: tuple[tuple[float, float], ...]
    etiquette: int


# Fonction de découpage : (image, annotation) -> {identifiant de place: vignette}
Decoupage = Callable[[np.ndarray, ImageAnnotee], dict[str, np.ndarray]]


def lister_images(dossier: Path = config.DOSSIER_PKLOT) -> list[ImageAnnotee]:
    """Recense les photos annotées, triées par chemin. Les XML ne sont pas ouverts."""
    dossier = Path(dossier)
    if not dossier.is_dir():
        raise FileNotFoundError(f"Dossier PKLot introuvable : {dossier}")

    images = []
    for annotation in sorted(dossier.rglob("*.xml")):
        image = annotation.with_suffix(".jpg")
        if not image.is_file():
            journal.warning("Annotation sans image, ignorée : %s", annotation)
            continue
        # La date vient du nom de la photo : PKLot en range quelques-unes dans le
        # dossier d'un autre jour, ce qui fausserait la séparation par journée.
        jour = _JOUR.match(annotation.stem)
        if not jour:
            raise ValueError(
                f"Arborescence inattendue : {annotation}. "
                "Attendu : <caméra>/<météo>/<AAAA-MM-JJ>/<AAAA-MM-JJ_HH_MM_SS>.xml"
            )
        meteo, camera = annotation.parents[1].name, annotation.parents[2].name
        images.append(ImageAnnotee(image, annotation, camera, meteo, jour.group()))

    if not images:
        raise ValueError(
            f"Aucune image annotée en XML dans {dossier}. "
            "Vérifie que tu utilises la version originale de PKLot."
        )
    return images


def lire_places(annotation: Path) -> list[Place]:
    """Lit les places d'un XML. Celles à l'état inconnu ou mal décrites sont ignorées."""
    places = []
    for espace in ET.parse(annotation).getroot().iter("space"):
        etiquette = _ETAT_VERS_CLASSE.get(espace.get("occupied"))
        if etiquette is None:
            continue
        coins = tuple(
            (float(point.get("x")), float(point.get("y")))
            for point in espace.iterfind("contour/*")
        )
        if len(coins) != 4:
            journal.warning("Place %s sans quatre coins, ignorée : %s", espace.get("id"), annotation)
            continue
        places.append(Place(espace.get("id"), coins, etiquette))
    return places


def lire_image(chemin: Path) -> np.ndarray | None:
    """Lit une image en couleur (B, V, R). Renvoie None si elle est illisible.

    cv2.imread échoue sous Windows quand le chemin contient des accents ; on lit
    donc les octets avec NumPy avant de les décoder avec OpenCV.
    """
    octets = np.fromfile(chemin, dtype=np.uint8)
    return cv2.imdecode(octets, cv2.IMREAD_COLOR) if octets.size else None


def separer(
    images: Sequence[ImageAnnotee],
    par: str = config.SEPARATION_PAR,
    part_validation: float = config.PART_VALIDATION,
    part_test: float = config.PART_TEST,
    graine: int = config.GRAINE,
) -> dict[str, list[ImageAnnotee]]:
    """Répartit les images en trois ensembles sans élément commun.

    Les parts s'appliquent aux groupes tirés au sort : les journées si
    par="jour", les images si par="image". Une journée filmée par deux caméras
    reste entière dans un seul ensemble.
    """
    cles = {"jour": lambda i: i.jour, "image": lambda i: i.annotation}
    if par not in cles:
        raise ValueError(f"Séparation inconnue : {par!r}. Choix possibles : {sorted(cles)}")
    if part_validation <= 0 or part_test <= 0 or part_validation + part_test >= 1:
        raise ValueError("Les parts de validation et de test doivent être positives, de somme < 1.")

    cle = cles[par]
    groupes = sorted({cle(image) for image in images})
    if len(groupes) < len(ENSEMBLES):
        raise ValueError(f"Il faut au moins 3 groupes ({par}) pour séparer, trouvé : {len(groupes)}")

    reste, test = train_test_split(groupes, test_size=part_test, random_state=graine)
    apprentissage, validation = train_test_split(
        reste, test_size=part_validation / (1 - part_test), random_state=graine
    )
    ensemble_de = {
        groupe: nom
        for nom, membres in zip(ENSEMBLES, (apprentissage, validation, test))
        for groupe in membres
    }
    resultat = {nom: [] for nom in ENSEMBLES}
    for image in images:
        resultat[ensemble_de[cle(image)]].append(image)
    return resultat


def limiter(
    images: Sequence[ImageAnnotee], maximum: int | None, graine: int = config.GRAINE
) -> list[ImageAnnotee]:
    """Tire au hasard au plus `maximum` images, en gardant leur ordre (None = toutes)."""
    if maximum is None or len(images) <= maximum:
        return list(images)
    indices = random.Random(graine).sample(range(len(images)), maximum)
    return [images[i] for i in sorted(indices)]


def charger_vignettes(
    images: Iterable[ImageAnnotee], decouper: Decoupage
) -> tuple[list[np.ndarray], np.ndarray]:
    """Renvoie les vignettes et leurs étiquettes (0 = libre, 1 = occupée).

    Le découpage est confié à `decouper` : ce module lit les données, il ne sait
    pas découper. Une vignette sans étiquette connue est écartée.
    """
    vignettes, etiquettes = [], []
    for annotee in images:
        image = lire_image(annotee.image)
        if image is None:
            journal.warning("Image illisible, ignorée : %s", annotee.image)
            continue
        decoupees = decouper(image, annotee)
        for place in lire_places(annotee.annotation):
            if place.identifiant in decoupees:
                vignettes.append(decoupees[place.identifiant])
                etiquettes.append(place.etiquette)
    return vignettes, np.array(etiquettes, dtype=np.int64)


def resumer(images: Sequence[ImageAnnotee]) -> dict[str, object]:
    """Compte les images, les journées et la répartition par caméra et par météo."""
    return {
        "images": len(images),
        "jours": len({image.jour for image in images}),
        "cameras": dict(Counter(image.camera for image in images)),
        "meteo": dict(Counter(image.meteo for image in images)),
    }
