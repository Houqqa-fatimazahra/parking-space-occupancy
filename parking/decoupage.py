"""Étape 2 : découper chaque place avec des masques de coordonnées fixes.

Un masque associe à chaque place ses quatre coins dans l'image de la caméra :

    {"1": [[x, y], [x, y], [x, y], [x, y]], ...}

Les coins vont toujours dans le même ordre : haut-gauche, haut-droit,
bas-droit, bas-gauche. Un fichier de masques est réutilisé sur toutes les
images prises depuis la même position.

Une caméra « fixe » peut être déplacée : c'est arrivé à UFPR04 dans PKLot. Elle
a alors un fichier par position : UFPR04.json, UFPR04-2.json, etc.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np

from parking import config
from parking.donnees import Place

Coins = Sequence[Sequence[float]]
Masques = Mapping[str, Coins]


def ordonner_coins(coins: Coins) -> list[list[float]]:
    """Range quatre coins : haut-gauche, haut-droit, bas-droit, bas-gauche.

    PKLot ne commence pas toujours par le même coin. On tourne autour du centre
    dans le sens horaire (l'axe y d'une image descend), en partant du coin le
    plus proche de l'origine. La vignette n'est donc jamais vue en miroir.
    """
    points = np.array(coins, dtype=float)
    if points.shape != (4, 2):
        raise ValueError(f"Une place doit avoir quatre coins (x, y), reçu : {points.shape}")
    dx, dy = (points - points.mean(axis=0)).T
    points = points[np.argsort(np.arctan2(dy, dx))]
    return np.roll(points, -int(points.sum(axis=1).argmin()), axis=0).tolist()


def ecart_masques(masques: Masques, places: Iterable[Place]) -> float:
    """Plus grand décalage, en pixels, entre les masques et les places d'une image.

    Un écart proche de 0 confirme que la caméra n'a pas bougé. Sans aucune place
    commune, la comparaison est impossible et l'écart est infini.
    """
    ecarts = [
        np.linalg.norm(np.subtract(masques[p.identifiant], ordonner_coins(p.coins)), axis=1).max()
        for p in places
        if p.identifiant in masques
    ]
    return float(max(ecarts, default=np.inf))


def choisir_position(
    positions: Sequence[Masques], places: Sequence[Place], tolerance: float = config.TOLERANCE_MASQUES
) -> int | None:
    """Numéro (à partir de 0) des masques qui correspondent à une image, ou None."""
    ecarts = [ecart_masques(masques, places) for masques in positions]
    if not ecarts or min(ecarts) > tolerance:
        return None
    return ecarts.index(min(ecarts))


def creer_masques(
    annotations: Iterable[Sequence[Place]],
) -> tuple[list[dict[str, list[list[float]]]], list[int | None]]:
    """Fixe les masques d'une caméra à partir des places annotées sur ses images.

    Renvoie un jeu de masques par position de la caméra, puis le numéro de la
    position de chaque image (None si l'image n'a aucune place annotée). Une image
    peut ne pas annoter toutes les places : les suivantes complètent les masques.
    """
    positions, numeros = [], []
    for places in annotations:
        numero = choisir_position(positions, places)
        if numero is None and places:
            positions.append({})
            numero = len(positions) - 1
        for place in places:
            if place.identifiant not in positions[numero]:
                positions[numero][place.identifiant] = ordonner_coins(place.coins)
        numeros.append(numero)
    return positions, numeros


def chemin_masques(camera: str, dossier: Path = config.DOSSIER_MASQUES, numero: int = 0) -> Path:
    """Fichier de masques d'une caméra : CAM.json, puis CAM-2.json, CAM-3.json..."""
    return Path(dossier) / (f"{camera}-{numero + 1}.json" if numero else f"{camera}.json")


def sauver_masques(masques: Masques, chemin: Path) -> None:
    """Écrit les masques en JSON, une place par ligne."""
    lignes = (f"  {json.dumps(nom)}: {json.dumps(coins)}" for nom, coins in masques.items())
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text("{\n" + ",\n".join(lignes) + "\n}\n", encoding="utf-8")


def charger_masques(chemin: Path) -> dict[str, list[list[float]]]:
    """Lit un fichier de masques."""
    return json.loads(chemin.read_text(encoding="utf-8"))


def charger_positions(
    camera: str, dossier: Path = config.DOSSIER_MASQUES
) -> list[dict[str, list[list[float]]]]:
    """Lit les masques de toutes les positions d'une caméra, dans l'ordre."""
    positions = [charger_masques(chemin_masques(camera, dossier))]
    while (chemin := chemin_masques(camera, dossier, len(positions))).is_file():
        positions.append(charger_masques(chemin))
    return positions


def decouper_place(
    image: np.ndarray, coins: Coins, taille: tuple[int, int] = config.TAILLE
) -> np.ndarray:
    """Redresse le quadrilatère d'une place en une vignette rectangulaire."""
    source = np.array(coins, dtype=np.float32)
    centre_x, centre_y = source.mean(axis=0)
    if not (0 <= centre_x < image.shape[1] and 0 <= centre_y < image.shape[0]):
        raise ValueError("Masque hors de l'image : vérifie la caméra et la résolution.")

    largeur, hauteur = taille
    cible = np.array(
        [(0, 0), (largeur - 1, 0), (largeur - 1, hauteur - 1), (0, hauteur - 1)],
        dtype=np.float32,
    )
    homographie = cv2.getPerspectiveTransform(source, cible)
    return cv2.warpPerspective(image, homographie, taille)


def decouper_parking(image: np.ndarray, masques: Masques) -> dict[str, np.ndarray]:
    """Découpe toutes les places d'une image : {identifiant: vignette}."""
    return {nom: decouper_place(image, coins) for nom, coins in masques.items()}
