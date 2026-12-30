"""Démonstration : état de chaque place sur une photo de parking.

    streamlit run app.py

L'application n'ajoute aucun calcul : elle appelle le même `Reconnaisseur` que
la commande `python main.py predire`.
"""

import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from parking import config, decoupage, modele
from parking.reconnaissance import COULEURS, LIBRE, OCCUPEE, Reconnaisseur

DOSSIER_EXEMPLES = config.RACINE / "exemples"
CAMERAS = ("PUCPR", "UFPR04", "UFPR05")
# Dates de PKLot pour chaque fichier de masques. UFPR04 a été déplacée deux fois.
PERIODES = {
    "PUCPR": ("2012-09-11", "2012-11-20"),
    "UFPR04": ("2012-12-07", "2012-12-27"),
    "UFPR04-2": ("2012-12-28", "2012-12-29"),
    "UFPR04-3": ("2013-01-15", "2013-01-29"),
    "UFPR05": ("2013-02-22", "2013-04-16"),
}
TAILLE_PHOTO = (1280, 720)
MAX_MOTS = 50       # au-delà, les places sont trop petites pour y écrire un mot


def masque_selon_nom(nom: str) -> str | None:
    """Fichier de masques d'après la date contenue dans un nom de photo PKLot."""
    date = re.search(r"\d{4}-\d{2}-\d{2}(?=_)", nom)
    if date:
        for masque, (debut, fin) in PERIODES.items():
            if debut <= date.group() <= fin:
                return masque
    return None


def jour(date: str) -> str:
    return "/".join(reversed(date.split("-")))


@st.cache_resource
def charger_reconnaisseur(masque: str) -> Reconnaisseur:
    return Reconnaisseur.charger(modele.CHEMIN_MODELE, decoupage.chemin_masques(masque))


def dessiner(image: np.ndarray, reconnaisseur: Reconnaisseur, decisions: dict) -> np.ndarray:
    """Colore chaque place : vert si libre, rouge si occupée, avec le mot s'il y a la place."""
    fond = image.copy()
    contours = {nom: np.array(reconnaisseur.masques[nom]).round().astype(np.int32) for nom in decisions}
    for nom, decision in decisions.items():
        cv2.fillPoly(fond, [contours[nom]], COULEURS[decision.verdict])
    sortie = cv2.addWeighted(fond, 0.3, image, 0.7, 0)
    if len(decisions) <= MAX_MOTS:
        return reconnaisseur.annoter_parking(sortie, decisions)
    for nom, decision in decisions.items():
        cv2.polylines(sortie, [contours[nom]], True, COULEURS[decision.verdict], 2, cv2.LINE_AA)
    return sortie


def analyser(image: np.ndarray, masque: str) -> dict:
    reconnaisseur = charger_reconnaisseur(masque)
    debut = time.perf_counter()
    decisions = reconnaisseur.classer_parking(image)
    duree = time.perf_counter() - debut
    comptes = Counter(decision.verdict for decision in decisions.values())
    return {
        "image": dessiner(image, reconnaisseur, decisions),
        "libres": comptes[LIBRE],
        "occupees": comptes[OCCUPEE],
        "duree_ms": duree * 1000,
    }


def choisir_photo() -> tuple[str, bytes] | None:
    source = st.radio("Photo", ("Exemple", "Mon fichier"), horizontal=True)
    if source == "Mon fichier":
        fichier = st.file_uploader("Photo du parking", type=("jpg", "jpeg", "png"))
        return (fichier.name, fichier.getvalue()) if fichier else None
    exemples = sorted(DOSSIER_EXEMPLES.glob("*.jpg"), reverse=True)
    if not exemples:
        st.warning("Le dossier « exemples » est vide.")
        return None
    chemin: Path = st.selectbox("Exemple", exemples, format_func=lambda c: c.stem.replace("_", " ", 1))
    return chemin.name, chemin.read_bytes()


def choisir_masque(nom: str) -> str:
    """La caméra est proposée d'après la date de la photo ; l'utilisateur peut la changer."""
    propose = masque_selon_nom(nom)
    camera_proposee = propose.split("-")[0] if propose else CAMERAS[0]
    camera = st.selectbox("Caméra", CAMERAS, index=CAMERAS.index(camera_proposee), key=f"camera-{nom}")
    if camera != "UFPR04":
        masque = camera
    else:
        positions = [m for m in PERIODES if m.startswith("UFPR04")]
        masque = st.selectbox(
            "Position de la caméra",
            positions,
            index=positions.index(propose) if propose in positions else 0,
            format_func=lambda m: f"Du {jour(PERIODES[m][0])} au {jour(PERIODES[m][1])}",
            key=f"position-{nom}",
        )
    if propose is None:
        st.info("La date de la photo est inconnue : vérifie la caméra. Le système ne connaît que ces trois vues.")
    elif propose != masque:
        st.warning(f"D'après sa date, cette photo vient de {propose.split('-')[0]}, position "
                   f"du {jour(PERIODES[propose][0])}. Les masques choisis ne correspondent pas.")
    return masque


st.set_page_config(page_title="Places de parking", layout="wide")
st.html("<style>.stMainBlockContainer{padding-top:2.5rem;padding-bottom:1rem}</style>")
st.title("Détection des places de parking")

reglages, resultat = st.columns([1, 3], gap="large")

with reglages:
    photo = choisir_photo()
    masque = choisir_masque(photo[0]) if photo else None
    lancer = st.button("Analyser", type="primary", disabled=photo is None, width="stretch")

with resultat:
    if photo is None:
        st.info("Choisis une photo, puis clique sur « Analyser ».")
        st.stop()

    image = cv2.imdecode(np.frombuffer(photo[1], dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Cette image est illisible.")
        st.stop()
    if image.shape[1::-1] != TAILLE_PHOTO:
        st.error(f"Photo de {image.shape[1]} × {image.shape[0]} pixels. Les masques sont prévus "
                 "pour les photos PKLot de 1280 × 720 pixels.")
        st.stop()

    # Un résultat ne reste affiché que pour la photo et la caméra analysées.
    cle = (photo[0], hash(photo[1]), masque)
    if lancer:
        try:
            st.session_state["analyse"] = (cle, analyser(image, masque))
        except (FileNotFoundError, ValueError) as erreur:
            st.error(str(erreur))
            st.stop()
    cle_analysee, analyse = st.session_state.get("analyse", (None, None))

    if cle_analysee == cle:
        libres, occupees, total = st.columns(3)
        libres.metric(":green[Places libres]", analyse["libres"])
        occupees.metric(":red[Places occupées]", analyse["occupees"])
        total.metric("Places analysées", analyse["libres"] + analyse["occupees"])
        st.image(analyse["image"], channels="BGR", width="stretch")
        st.caption(f"Vert : libre. Rouge : occupée. Analyse en {analyse['duree_ms']:.0f} ms. "
                   "LBP + HOG + SVM linéaire, 99,2 % d'accuracy sur le test. Photo PKLot (CC BY 4.0).")
    else:
        st.image(image, channels="BGR", width="stretch")
