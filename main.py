"""Ligne de commande du projet. Ordre habituel :

    python main.py masques                              masques fixes de chaque caméra
    python main.py entrainer                            dataset -> modèle sauvegardé
    python main.py evaluer                              mesures -> resultats/
    python main.py predire photo.jpg --camera UFPR04    image ou vidéo annotée

Ce fichier enchaîne les modules de `parking/` et ne fait aucun calcul lui-même.
"""

import argparse
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

from parking import config, decoupage, donnees, evaluation, modele
from parking.caracteristiques import vectoriser
from parking.reconnaissance import LIBRE, OCCUPEE, Reconnaisseur, ecrire_image

VIDEOS = {".mp4", ".avi", ".mov", ".mkv"}


def charger_ensemble(args: argparse.Namespace, nom: str) -> tuple:
    """Images, vignettes et étiquettes d'un ensemble (apprentissage, validation ou test)."""
    images = donnees.separer(donnees.lister_images(args.pklot))[nom]
    images = donnees.limiter(images, config.MAX_IMAGES[nom])
    positions = {
        camera: decoupage.charger_positions(camera, args.masques)
        for camera in {image.camera for image in images}
    }
    masques = {}
    for image in images:
        places = donnees.lire_places(image.annotation)
        numero = decoupage.choisir_position(positions[image.camera], places)
        if numero is not None:
            masques[image] = positions[image.camera][numero]
    if len(masques) < len(images):
        print(f"{len(images) - len(masques)} images écartées : aucun masque ne leur correspond")
    images = list(masques)
    vignettes, y = donnees.charger_vignettes(
        images, lambda image, annotee: decoupage.decouper_parking(image, masques[annotee])
    )
    if not vignettes:
        raise ValueError(f"Aucune place étiquetée dans l'ensemble {nom}.")
    print(f"Ensemble {nom} : {len(images)} images, {len(vignettes)} places")
    return images, vignettes, y


def commande_masques(args: argparse.Namespace) -> None:
    par_camera = defaultdict(list)
    for image in sorted(donnees.lister_images(args.pklot), key=lambda image: image.jour):
        par_camera[image.camera].append(image)
    for camera, images in par_camera.items():
        positions, numeros = decoupage.creer_masques(
            donnees.lire_places(image.annotation) for image in images
        )
        for numero, masques in enumerate(positions):
            jours = [image.jour for image, n in zip(images, numeros) if n == numero]
            chemin = decoupage.chemin_masques(camera, args.masques, numero)
            decoupage.sauver_masques(masques, chemin)
            print(
                f"{chemin.stem} : {len(masques)} places, {len(jours)} images "
                f"du {jours[0]} au {jours[-1]} -> {chemin}"
            )
        if len(positions) > 1:
            print(f"  La caméra {camera} a changé de position : un fichier de masques par position.")


def commande_entrainer(args: argparse.Namespace) -> None:
    _, vignettes, y = charger_ensemble(args, "apprentissage")
    modele.sauver_modele(modele.entrainer(vectoriser(vignettes), y), args.modele)
    print(f"Modèle sauvegardé -> {args.modele}")


def commande_evaluer(args: argparse.Namespace) -> None:
    svm = modele.charger_modele(args.modele)
    images, vignettes, y = charger_ensemble(args, args.ensemble)
    y_predit = modele.predire(svm, vectoriser(vignettes))
    mesures = evaluation.evaluer(y, y_predit)
    chemin = args.resultats / f"mesures_{args.ensemble}.json"
    evaluation.sauver_resultats(
        {
            "ensemble": args.ensemble,
            "separation_par": config.SEPARATION_PAR,
            "graine": config.GRAINE,
            "donnees": donnees.resumer(images),
            "mesures": mesures,
            "decisions_modifiees_par_difficulte_simulee": evaluation.tester_robustesse(
                svm, vignettes, y_predit
            ),
        },
        chemin,
    )
    for nom in ("accuracy", "precision", "rappel", "f1"):
        print(f"{nom:<10}: {mesures[nom]:.4f}")
    print("matrice   :", mesures["matrice_confusion"])
    print(f"Résultats sauvegardés -> {chemin}")


def commande_predire(args: argparse.Namespace) -> None:
    if not args.source.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {args.source}")
    reconnaisseur = Reconnaisseur.charger(
        args.modele, decoupage.chemin_masques(args.camera, args.masques)
    )
    if args.source.suffix.lower() in VIDEOS:
        sortie = args.resultats / f"{args.source.stem}_annotee.mp4"
        print(f"{reconnaisseur.annoter_video(args.source, sortie)} images traitées -> {sortie}")
        return

    image = donnees.lire_image(args.source)
    if image is None:
        raise ValueError(f"Image illisible : {args.source}")
    decisions = reconnaisseur.classer_parking(image)
    sortie = args.resultats / f"{args.source.stem}_annotee.jpg"
    ecrire_image(reconnaisseur.annoter_parking(image, decisions), sortie)
    comptes = Counter(decision.verdict for decision in decisions.values())
    print(f"{comptes[LIBRE]} places libres, {comptes[OCCUPEE]} occupées -> {sortie}")


def creer_analyseur() -> argparse.ArgumentParser:
    dossiers = argparse.ArgumentParser(add_help=False)
    dossiers.add_argument("--pklot", type=Path, default=config.DOSSIER_PKLOT, help="dossier du dataset")
    dossiers.add_argument("--masques", type=Path, default=config.DOSSIER_MASQUES, help="dossier des masques")
    dossiers.add_argument("--modele", type=Path, default=modele.CHEMIN_MODELE, help="fichier du modèle")
    dossiers.add_argument("--resultats", type=Path, default=config.DOSSIER_RESULTATS, help="dossier des résultats")

    analyseur = argparse.ArgumentParser(description="Détection de l'occupation des places de parking")
    commandes = analyseur.add_subparsers(dest="commande", required=True)

    def ajouter(nom, fonction, aide):
        commande = commandes.add_parser(nom, parents=[dossiers], help=aide, description=aide)
        commande.set_defaults(fonction=fonction)
        return commande

    ajouter("masques", commande_masques, "crée les masques fixes de chaque caméra")
    ajouter("entrainer", commande_entrainer, "entraîne le SVM linéaire et le sauvegarde")
    evaluer = ajouter("evaluer", commande_evaluer, "mesure la qualité du modèle")
    evaluer.add_argument("--ensemble", choices=("validation", "test"), default="test")
    predire = ajouter("predire", commande_predire, "annote une image ou une vidéo")
    predire.add_argument("source", type=Path, help="image ou vidéo de la caméra")
    predire.add_argument("--camera", required=True, help="nom du fichier de masques, par exemple UFPR04 ou UFPR04-2")
    return analyseur


def main(arguments: list[str] | None = None) -> None:
    logging.basicConfig(format="%(levelname)s : %(message)s")
    args = creer_analyseur().parse_args(arguments)
    try:
        args.fonction(args)
    except FileNotFoundError as erreur:
        sys.exit(f"Erreur : {erreur}\nOrdre des commandes : masques, entrainer, evaluer, predire.")
    except ValueError as erreur:
        sys.exit(f"Erreur : {erreur}")


if __name__ == "__main__":
    main()
