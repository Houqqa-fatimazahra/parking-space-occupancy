"""Parking fabriqué, partagé par les tests de reconnaissance et de la ligne de commande."""

import numpy as np
import pytest

from parking.modele import entrainer
from tests.test_modele import fabriquer, fabriquer_vignettes

# Quatre places de 64 x 64 pixels côte à côte.
MASQUES = {
    str(i + 1): [[x, 40], [x + 63, 40], [x + 63, 103], [x, 103]]
    for i, x in enumerate(range(6, 290, 72))
}


def creer_scene(graine):
    """Renvoie une image de parking et l'état de chaque place (0 libre, 1 occupée)."""
    alea = np.random.default_rng(graine)
    etats = alea.permutation([0, 1, 0, 1])
    paires = fabriquer_vignettes(2 * len(MASQUES), graine)
    image = np.full((144, 300, 3), 80, np.uint8)
    for i, (coins, etat) in enumerate(zip(MASQUES.values(), etats)):
        x, y = coins[0]
        image[y : y + 64, x : x + 64] = paires[2 * i + etat]
    return image, dict(zip(MASQUES, etats.tolist()))


@pytest.fixture(scope="session")
def modele_entraine():
    return entrainer(*fabriquer(40, graine=1))
