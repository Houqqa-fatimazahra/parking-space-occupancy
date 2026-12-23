"""Étapes 7 et 8 : entraîner, sauvegarder et utiliser le SVM linéaire.

Le modèle réunit la mise à l'échelle et le SVM. Les moyennes et écarts-types
sont donc calculés sur les seules données d'apprentissage, puis réutilisés
tels quels sur les nouvelles vignettes.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from parking import config
from parking.caracteristiques import LONGUEUR

CHEMIN_MODELE = config.DOSSIER_MODELES / "svm_lineaire.joblib"


def entrainer(
    X: np.ndarray, y: np.ndarray, C: float = config.SVM_C, max_iter: int = config.SVM_MAX_ITER
) -> Pipeline:
    """Entraîne le SVM linéaire sur les vecteurs X et leurs étiquettes y."""
    svm = LinearSVC(C=C, max_iter=max_iter, dual="auto", random_state=config.GRAINE)
    return make_pipeline(StandardScaler(), svm).fit(X, y)


def predire(modele: Pipeline, X: np.ndarray) -> np.ndarray:
    """Classe de chaque ligne de X : 0 = libre, 1 = occupée. Accepte un seul vecteur."""
    return modele.predict(np.atleast_2d(X))


def sauver_modele(modele: Pipeline, chemin: Path = CHEMIN_MODELE) -> None:
    """Écrit le modèle entraîné sur le disque."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, chemin)


def charger_modele(chemin: Path = CHEMIN_MODELE) -> Pipeline:
    """Relit un modèle entraîné.

    À n'utiliser que sur un fichier de confiance : charger un fichier joblib
    peut exécuter du code.
    """
    if not chemin.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {chemin}. Entraîne-le d'abord.")
    modele = joblib.load(chemin)
    if modele.n_features_in_ != LONGUEUR:
        raise ValueError(
            f"Ce modèle attend {modele.n_features_in_} caractéristiques, les réglages actuels "
            f"en produisent {LONGUEUR}. Entraîne-le de nouveau."
        )
    return modele
