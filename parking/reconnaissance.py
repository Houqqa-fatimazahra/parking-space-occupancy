"""Étapes 9 et 10 : décider si une place est libre ou occupée, et l'afficher.

    reconnaisseur = Reconnaisseur.charger(chemin_modele, chemin_masques)
    decisions = reconnaisseur.classer_parking(image)
    annotee = reconnaisseur.annoter_parking(image, decisions)
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from sklearn.pipeline import Pipeline

from parking.caracteristiques import vectoriser
from parking.decoupage import Masques, charger_masques, decouper_parking
from parking.modele import charger_modele

LIBRE, OCCUPEE = "Libre", "Occupee"     # sans accent : cv2.putText ne les affiche pas
COULEURS = {LIBRE: (80, 200, 60), OCCUPEE: (70, 70, 230)}       # bleu, vert, rouge


class Decision(NamedTuple):
    """Verdict et score du SVM. Plus le score est loin de 0, plus la décision est nette.

    Le score n'est pas une probabilité.
    """

    verdict: str
    score: float


@dataclass(frozen=True)
class Reconnaisseur:
    """Un modèle entraîné et les masques d'une caméra."""

    modele: Pipeline
    masques: Masques

    @classmethod
    def charger(cls, chemin_modele: Path, chemin_masques: Path) -> "Reconnaisseur":
        """Lit le modèle entraîné et les masques de la caméra."""
        return cls(charger_modele(chemin_modele), charger_masques(chemin_masques))

    def decider(self, vignettes: Sequence[np.ndarray]) -> list[Decision]:
        """Décision pour chaque vignette découpée : occupée si le score est positif."""
        if not vignettes:
            return []
        scores = self.modele.decision_function(vectoriser(vignettes))
        return [Decision(OCCUPEE if score > 0 else LIBRE, float(score)) for score in scores]

    def classer_place(self, vignette: np.ndarray) -> Decision:
        """Classe une seule place."""
        return self.decider([vignette])[0]

    def classer_parking(self, image: np.ndarray) -> dict[str, Decision]:
        """Classe toutes les places d'une image de la caméra."""
        vignettes = decouper_parking(image, self.masques)
        return dict(zip(vignettes, self.decider(list(vignettes.values()))))

    def annoter_parking(self, image: np.ndarray, decisions: Mapping[str, Decision]) -> np.ndarray:
        """Dessine le contour et le verdict de chaque place sur une copie de l'image."""
        sortie = image.copy()
        for nom, decision in decisions.items():
            coins = np.array(self.masques[nom])
            couleur = COULEURS[decision.verdict]
            cv2.polylines(sortie, [coins.round().astype(np.int32)], True, couleur, 2, cv2.LINE_AA)
            _ecrire_au_centre(sortie, decision.verdict, coins.mean(axis=0), couleur)
        return sortie

    def annoter_video(self, source: Path, sortie: Path) -> int:
        """Annote chaque image d'une vidéo. Renvoie le nombre d'images traitées."""
        lecture = cv2.VideoCapture(str(source))
        ecriture = None
        nombre = 0
        try:
            while True:
                lue, image = lecture.read()
                if not lue:
                    break
                if ecriture is None:
                    ecriture = _ouvrir_video(sortie, image, lecture.get(cv2.CAP_PROP_FPS))
                ecriture.write(self.annoter_parking(image, self.classer_parking(image)))
                nombre += 1
        finally:
            lecture.release()
            if ecriture is not None:
                ecriture.release()
        if not nombre:
            raise ValueError(f"Vidéo illisible : {source}")
        return nombre


def ecrire_image(image: np.ndarray, chemin: Path) -> None:
    """Enregistre une image, y compris sous Windows dans un dossier accentué."""
    reussi, octets = cv2.imencode(chemin.suffix, image)
    if not reussi:
        raise ValueError(f"Format d'image non pris en charge : {chemin}")
    chemin.parent.mkdir(parents=True, exist_ok=True)
    octets.tofile(chemin)


def _ecrire_au_centre(image: np.ndarray, texte: str, centre: np.ndarray, couleur: tuple) -> None:
    """Écrit un mot centré, avec un contour noir pour rester lisible partout."""
    police, echelle = cv2.FONT_HERSHEY_SIMPLEX, 0.45
    (largeur, hauteur), _ = cv2.getTextSize(texte, police, echelle, 1)
    origine = (int(centre[0] - largeur / 2), int(centre[1] + hauteur / 2))
    cv2.putText(image, texte, origine, police, echelle, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, texte, origine, police, echelle, couleur, 1, cv2.LINE_AA)


def _ouvrir_video(chemin: Path, image: np.ndarray, images_par_seconde: float) -> cv2.VideoWriter:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    hauteur, largeur = image.shape[:2]
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    ecriture = cv2.VideoWriter(str(chemin), codec, images_par_seconde or 25.0, (largeur, hauteur))
    if not ecriture.isOpened():
        raise ValueError(f"Impossible d'écrire la vidéo : {chemin}")
    return ecriture
