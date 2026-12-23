# Parking Space Occupancy Detection

Détection automatique des places de parking **libres** et **occupées** à partir d'images ou de vidéos, avec du Machine Learning classique.

![Présentation interactive : la spirale du projet](docs/captures/presentation_spirale.png)

| | |
|---|---|
| **Sujet** | Sujet 20, Parking Space Occupancy Detection (image / vidéo) |
| **Tâche** | Classification binaire : libre (0) ou occupée (1) |
| **Données** | PKLot Dataset (Kaggle) |
| **Caractéristiques** | Texture LBP et forme HOG |
| **Modèle** | SVM linéaire, `LinearSVC` de Scikit-Learn |
| **Autrices** | Fatima Zahra Houqqa et Oumaima Channani |

## Présentation du projet

Une caméra fixe filme un parking. Chaque place se trouve donc toujours au même endroit dans l'image. Le projet découpe chaque place avec un masque fixe, décrit sa texture et sa forme par des nombres, puis laisse un SVM linéaire décider : libre ou occupée.

La **présentation interactive** explique chaque étape avec une scène 3D animée. Ouvrez [`docs/index.html`](docs/index.html) dans un navigateur.

| Texture (LBP) | Séparation (SVM) |
|---|---|
| ![Scène LBP](docs/captures/presentation_lbp.png) | ![Scène SVM](docs/captures/presentation_svm.png) |

## Architecture

Chaque étape de la présentation correspond à un module.

| Étape | Présentation | Module |
|---|---|---|
| 1 | Dataset PKLot | `donnees.py` |
| 2 | Découpage avec des masques fixes | `decoupage.py` |
| 3 | L'image numérique | étape explicative, sans module |
| 4 | Prétraitement : gris, taille commune, contraste | `pretraitement.py` |
| 5 | Texture LBP (256 valeurs) | `lbp.py` |
| 6 | Forme HOG (1764 valeurs) | `hog.py` |
| 7 | Vecteur LBP + HOG (2020 valeurs) et SVM linéaire | `caracteristiques.py`, `modele.py` |
| 8 | Apprentissage du SVM | `modele.py` |
| 9 et 10 | Reconnaissance et décision | `reconnaissance.py` |
| 11 et 12 | Matrice de confusion, Accuracy, Precision, Recall, F1 | `evaluation.py` |
| 13 | Limites, avec difficultés simulées | `evaluation.py` |
| 14 | Améliorations possibles | pistes futures, sans module |

Les tailles des vecteurs correspondent aux réglages actuels de `parking/config.py`, qui réunit tous les paramètres du projet.

### Choix de l'implémentation

- **Séparation par journée.** PKLot contient des photos prises à quelques minutes d'intervalle, donc presque identiques. Une journée entière va dans un seul ensemble (apprentissage, validation ou test), sinon les scores seraient trompeurs. L'extrait de code de l'étape 7 de la présentation montre un tirage aléatoire simple, et l'étape 11 explique cette limite. Le réglage `SEPARATION_PAR = "image"` reproduit ce tirage image par image.
- **Lecture directe de PKLot.** L'extrait de l'étape 1 lit des vignettes déjà rangées par classe. Le projet part des photos et de leurs annotations XML, puis découpe lui-même les vignettes.
- **Un jeu de masques par position de caméra.** Dans PKLot, la caméra UFPR04 a été déplacée pendant les prises de vue. Avec un seul jeu de masques, une partie de ses places serait découpée au mauvais endroit. La commande `masques` détecte ce déplacement et crée un fichier par position. C'est l'application directe de l'étape 13 de la présentation : si la caméra bouge, les masques sont à refaire.
- **Nombre d'images limité.** `MAX_IMAGES` fixe le nombre d'images utilisées par ensemble, pour ménager la mémoire. `None` les utilise toutes.

## Installation

Python 3.10 ou plus récent est nécessaire.

```bash
git clone <adresse-du-depot>
cd parking-space-occupancy
python -m venv .venv
```

Activez l'environnement :

```bash
source .venv/bin/activate      # Linux et macOS
.venv\Scripts\activate         # Windows
```

Installez les dépendances et vérifiez l'installation :

```bash
pip install -r requirements.txt
python -m pytest
```

## Télécharger PKLot

Le dataset est une dépendance externe : il n'est pas dans le dépôt. Les tests et la présentation fonctionnent sans lui. Les commandes `masques`, `entrainer` et `evaluer` en ont besoin.

**1. Télécharger l'archive.** Prenez la version originale, `PKLot.tar.gz` (4,6 Go), sur le [site de ses auteurs](https://web.inf.ufpr.br/vri/databases/parking-lot-database/). Elle ne demande pas de compte. Si vous passez par Kaggle, vérifiez que chaque image de parking est accompagnée d'un fichier `.xml` : les versions converties dans un autre format d'annotation ne sont pas prises en charge.

La connexion peut couper pendant un si gros téléchargement. Cette commande reprend là où elle s'est arrêtée :

```bash
curl -L -C - -o PKLot.tar.gz https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
```

**2. Extraire les images dans `donnees/`.** Placez l'archive à la racine du dépôt, puis lancez :

```bash
mkdir donnees
tar -xzf PKLot.tar.gz -C donnees PKLot/PKLot
```

`PKLot/PKLot` limite l'extraction aux photos entières et à leurs annotations. L'archive contient aussi `PKLotSegmented`, des centaines de milliers de vignettes déjà découpées dont le projet n'a pas besoin, puisqu'il fait lui-même le découpage.

**3. Vérifier l'emplacement.** Vous devez obtenir :

```text
donnees/PKLot/PKLot/
├── PUCPR/
├── UFPR04/
│   └── Sunny/
│       └── 2012-12-07/
│           ├── 2012-12-07_16_57_25.jpg
│           └── 2012-12-07_16_57_25.xml
└── UFPR05/
```

```bash
python -c "from parking.donnees import *; print(resumer(lister_images()))"
```

Cette commande affiche le nombre d'images, de journées, de caméras et de conditions météo. Les trois caméras doivent apparaître. Si le dataset est ailleurs sur votre disque, ajoutez `--pklot <dossier>` aux commandes ci-dessous.

## Utilisation

Les commandes se lancent depuis la racine du dépôt, dans cet ordre.

| Commande | Rôle | Produit |
|---|---|---|
| `python main.py masques` | Crée les masques fixes de chaque caméra | `masques/<caméra>.json`, un fichier par position |
| `python main.py entrainer` | Entraîne le SVM linéaire | `modeles/svm_lineaire.joblib` |
| `python main.py evaluer` | Mesure le modèle sur l'ensemble de test | `resultats/mesures_test.json` |
| `python main.py predire <fichier> --camera <nom>` | Annote une image ou une vidéo | `resultats/<fichier>_annotee.jpg` ou `.mp4` |

Exemples :

```bash
python main.py predire photo.jpg --camera UFPR04
python main.py predire film.mp4 --camera UFPR04
python main.py evaluer --ensemble validation
```

- `masques` indique la période couverte par chaque fichier. Pour `predire`, donnez à `--camera` le nom du fichier qui correspond à la photo, par exemple `UFPR04` ou `UFPR04-2`.
- Pour comparer des réglages, utilisez l'ensemble de validation. Gardez le test pour la mesure finale.
- Relancez `entrainer` après toute modification de `config.py`.
- Les options `--pklot`, `--masques`, `--modele` et `--resultats` changent les emplacements par défaut. `python main.py <commande> --help` les détaille.
- Ne chargez que des modèles que vous avez entraînés : un fichier `joblib` peut exécuter du code.

## Résultats

Ces résultats ont été obtenus sur **un sous-ensemble de PKLot** : 746 photos disponibles, prises sur 95 journées par les trois caméras, dont 656 utilisées à cause de la limite `MAX_IMAGES`. Ils ne sont pas directement comparables à des travaux qui utilisent le dataset complet.

| Ensemble | Photos utilisées | Places étiquetées |
|---|---|---|
| Apprentissage | 400 | 22 865 |
| Validation | 100 | 3 877 |
| Test | 156 | 9 215 |

Aucune journée n'est partagée entre deux ensembles.

| Mesure | Validation | Test |
|---|---|---|
| Accuracy | 97,7 % | **98,6 %** |
| Precision | 96,8 % | **99,2 %** |
| Recall | 97,2 % | **97,7 %** |
| F1-score | 97,0 % | **98,4 %** |

Matrice de confusion sur le test, avec « occupée » comme classe positive :

| | Prédite libre | Prédite occupée |
|---|---|---|
| **Réellement libre** | VN : 4 888 | FP : 33 |
| **Réellement occupée** | FN : 100 | VP : 4 194 |

Sur le test, l'erreur la plus fréquente est d'annoncer libre une place occupée : 100 cas, contre 33 dans l'autre sens.

Part des décisions de test qui changent quand on simule une difficulté : 13,8 % pour un mauvais cadrage, 5,7 % pour une ombre partielle et 5,3 % pour la nuit. Le cadrage est donc le point le plus sensible.

Les valeurs exactes sont dans `resultats/mesures_test.json` et `resultats/mesures_validation.json`. Avec le dataset complet, relancez `masques`, `entrainer` et `evaluer` : les chiffres changeront.

La présentation interactive a été réalisée avant cet entraînement. Elle affiche donc « Non précisé » à la place des mesures.

### Parking annoté

![Parking annoté par le modèle](docs/captures/parking_annote.jpg)

Photo de l'ensemble de test, prise par la caméra UFPR05 le 15 mars 2013. Le modèle se trompe sur une place parmi les 40. Photo issue de PKLot (CC BY 4.0), annotations ajoutées par ce projet.

## Structure du dépôt

```text
parking-space-occupancy/
├── main.py                    ligne de commande
├── requirements.txt           dépendances
├── parking/                   le pipeline, un module par étape
│   ├── config.py              tous les réglages
│   ├── donnees.py
│   ├── decoupage.py
│   ├── pretraitement.py
│   ├── lbp.py
│   ├── hog.py
│   ├── caracteristiques.py
│   ├── modele.py
│   ├── reconnaissance.py
│   └── evaluation.py
├── masques/                   masques fixes, un JSON par position de caméra
├── resultats/                 mesures obtenues
├── tests/                     un fichier de test par module
├── rapport/                   rapport du projet (Word et PDF)
├── presentation/              présentation PowerPoint
└── docs/
    ├── index.html             présentation interactive
    └── captures/              images de ce README
```

Les dossiers `donnees/` (PKLot) et `modeles/` (modèle entraîné) sont créés à l'utilisation et ne sont pas versionnés. `masques/` et `resultats/` sont mis à jour par les commandes.

## Dépendances

| Bibliothèque | Rôle |
|---|---|
| NumPy | calcul sur les tableaux, LBP |
| OpenCV 4 | lecture des images, découpage, prétraitement, HOG |
| Scikit-Learn | SVM linéaire, séparation des données, mesures |
| joblib | sauvegarde du modèle |
| pytest | tests |

OpenCV doit rester en version 4 : le paquet `opencv-python` 5 n'inclut plus `HOGDescriptor`.

## Limites

Les ombres, la pluie, la nuit et les voitures mal cadrées peuvent tromper le système. Les masques sont à refaire si la caméra bouge. La commande `evaluer` mesure aussi la part de décisions qui changent quand on simule la nuit, une ombre ou un mauvais cadrage. Ces simulations ne remplacent pas de vraies images difficiles.

## Référence des données

Almeida, P., Oliveira, L. S., Silva Jr, E., Britto Jr, A., Koerich, A. _PKLot – A robust dataset for parking lot classification_. Expert Systems with Applications, 42(11), 4937-4949, 2015. Jeu de données sous licence CC BY 4.0.
