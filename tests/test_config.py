"""Vérifie que les réglages sont cohérents entre eux."""

from parking import config


def test_les_parts_laissent_des_donnees_pour_apprendre():
    assert 0 < config.PART_VALIDATION + config.PART_TEST < 1


def test_la_geometrie_hog_est_compatible_avec_la_vignette():
    for taille, bloc, decalage, cellule in zip(
        config.TAILLE, config.HOG_BLOC, config.HOG_DECALAGE, config.HOG_CELLULE
    ):
        assert (taille - bloc) % decalage == 0
        assert bloc % cellule == 0


def test_les_dossiers_sont_dans_le_depot():
    assert (config.RACINE / "parking" / "config.py").is_file()
    assert config.DOSSIER_PKLOT.is_relative_to(config.RACINE)
