"""Étapes 11 à 13 : mesurer la qualité du système et sauvegarder les résultats.

La classe positive est « occupée », comme dans la présentation :

    VP : occupée, prédite occupée        FP : libre, prédite occupée
    VN : libre, prédite libre            FN : occupée, prédite libre
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from parking import config
from parking.caracteristiques import vectoriser
from parking.modele import predire


def evaluer(y_vrai: np.ndarray, y_predit: np.ndarray) -> dict[str, object]:
    """Accuracy, précision, rappel, F1 et matrice de confusion."""
    vn, fp, fn, vp = confusion_matrix(
        y_vrai, y_predit, labels=[config.CLASSES["libre"], config.CLASSES["occupee"]]
    ).ravel().tolist()
    return {
        "places": len(y_vrai),
        "accuracy": float(accuracy_score(y_vrai, y_predit)),
        "precision": float(precision_score(y_vrai, y_predit, zero_division=0)),
        "rappel": float(recall_score(y_vrai, y_predit, zero_division=0)),
        "f1": float(f1_score(y_vrai, y_predit, zero_division=0)),
        "matrice_confusion": {"VN": vn, "FP": fp, "FN": fn, "VP": vp},
    }


# --- Étape 13 : difficultés simulées. Elles imitent les vraies, sans les remplacer. ---
def assombrir(image: np.ndarray) -> np.ndarray:
    """Imite une scène de nuit."""
    return cv2.convertScaleAbs(image, alpha=0.35, beta=0)


def ombre_partielle(image: np.ndarray) -> np.ndarray:
    """Imite une ombre qui coupe la place en deux."""
    sortie = image.copy()
    moitie = sortie.shape[1] // 2
    sortie[:, :moitie] = cv2.convertScaleAbs(sortie[:, :moitie], alpha=0.4)
    return sortie


def decaler(image: np.ndarray) -> np.ndarray:
    """Imite une voiture mal cadrée."""
    hauteur, largeur = image.shape[:2]
    translation = np.float32([[1, 0, largeur * 0.3], [0, 1, 0]])
    return cv2.warpAffine(image, translation, (largeur, hauteur), borderMode=cv2.BORDER_REFLECT)


DIFFICULTES = {"nuit": assombrir, "ombre": ombre_partielle, "cadrage": decaler}


def tester_robustesse(
    modele: Pipeline, vignettes: Sequence[np.ndarray], y_predit: np.ndarray
) -> dict[str, float]:
    """Part des décisions qui changent quand on ajoute chaque difficulté."""
    return {
        nom: float(np.mean(predire(modele, vectoriser([modifier(v) for v in vignettes])) != y_predit))
        for nom, modifier in DIFFICULTES.items()
    }


def sauver_resultats(resultats: Mapping[str, object], chemin: Path) -> None:
    """Écrit les résultats en JSON. C'est la source des chiffres du README et du rapport."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(resultats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
