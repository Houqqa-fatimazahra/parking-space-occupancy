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
| **Encadrante** | Pr. Houda Orchi, EMSI |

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

## Application de démonstration

Sous Windows, double-cliquez sur `lancer_app.bat`. La première fois, il installe les bibliothèques et demande internet. Sur les autres systèmes, une fois les dépendances installées :

```bash
streamlit run app.py
```

Choisissez une photo et sa caméra, puis cliquez sur « Analyser » : les places libres apparaissent en vert, les places occupées en rouge, avec leur nombre. Le modèle entraîné et cinq photos de l'ensemble de test (dossier `exemples/`) sont fournis, donc PKLot n'est pas nécessaire. L'application ne connaît que les trois caméras de PKLot, en 1280 × 720 pixels.

## Télécharger PKLot

Le dataset est une dépendance externe : il n'est pas dans le dépôt. Les tests, la présentation et l'application fonctionnent sans lui. Les commandes `masques`, `entrainer` et `evaluer` en ont besoin.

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

PKLot contient 12 416 photos annotées. Les masques ont été créés à partir de toutes. Pour ménager la mémoire, l'apprentissage et les mesures utilisent **1 750 photos** tirées au hasard, prises par les trois caméras sur 100 journées.

| Ensemble | Photos | Journées | Places étiquetées |
|---|---|---|---|
| Apprentissage | 1 000 | 65 | 54 913 |
| Validation | 250 | 15 | 14 294 |
| Test | 500 | 20 | 31 444 |

Aucune journée n'est partagée entre deux ensembles.

| Mesure | Validation | Test |
|---|---|---|
| Accuracy | 98,8 % | **99,2 %** |
| Precision | 98,9 % | **99,7 %** |
| Recall | 98,7 % | **98,6 %** |
| F1-score | 98,8 % | **99,1 %** |

Matrice de confusion sur le test, avec « occupée » comme classe positive :

| | Prédite libre | Prédite occupée |
|---|---|---|
| **Réellement libre** | VN : 16 769 | FP : 50 |
| **Réellement occupée** | FN : 202 | VP : 14 423 |

L'erreur la plus fréquente est d'annoncer libre une place occupée : 202 cas, contre 50 dans l'autre sens.

### Pourquoi LBP et HOG ensemble ?

Le réglage C de chaque version est choisi sur la validation.

| Descripteur | C retenu | Accuracy de test | Erreurs |
|---|---|---|---|
| LBP seul | 0,0001 | 94,7 % | 1 681 |
| HOG seul | 0,0003 | 98,9 % | 352 |
| **LBP + HOG** | 0,0003 | **99,2 %** | **252** |

`SVM_C` vaut donc 0,0003. Avec la valeur par défaut de Scikit-Learn (C = 1), l'accuracy de test est de 98,1 %.

### Limites mesurées

- **Difficultés simulées.** Part des décisions de test qui changent : 15,6 % pour un mauvais cadrage, 4,0 % pour la nuit et 1,1 % pour une ombre partielle.
- **Caméra inconnue.** Si une caméra est absente de l'apprentissage, l'accuracy sur ses photos tombe à 93,5 % (PUCPR), 88,6 % (UFPR05) et 51,6 % (UFPR04). Le système doit donc être entraîné avec des photos de la caméra où il sera utilisé.

Les mesures principales et les difficultés simulées sont dans `resultats/`. Les comparaisons de descripteurs et le test sur caméra inconnue sont détaillés dans le [rapport](rapport/rapport.pdf).

### Parking annoté

![Parking annoté par le modèle](docs/captures/parking_annote.jpg)

Photo de l'ensemble de test, prise par la caméra UFPR05 le 12 avril 2013. Le modèle se trompe sur une place parmi les 40. Photo issue de PKLot (CC BY 4.0), annotations ajoutées par ce projet.

## Structure du dépôt

```text
parking-space-occupancy/
├── main.py                    ligne de commande
├── app.py                     application de démonstration (Streamlit)
├── lancer_app.bat             installe et lance l'application sous Windows
├── exemples/                  photos PKLot pour l'application
├── modeles/                   modèle entraîné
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
├── rapport/                   rapport du projet (LaTeX et PDF)
├── tests/                     un fichier de test par module
└── docs/
    ├── index.html             présentation interactive
    └── captures/              images de ce README
```

Le dossier `donnees/` (PKLot) est créé à l'utilisation et n'est pas versionné. `masques/`, `modeles/` et `resultats/` sont mis à jour par les commandes.

## Dépendances

| Bibliothèque | Rôle |
|---|---|
| NumPy | calcul sur les tableaux, LBP |
| OpenCV 4 | lecture des images, découpage, prétraitement, HOG |
| Scikit-Learn | SVM linéaire, séparation des données, mesures |
| joblib | sauvegarde du modèle |
| Streamlit | application de démonstration |
| pytest | tests |

OpenCV doit rester en version 4 : le paquet `opencv-python` 5 n'inclut plus `HOGDescriptor`.

## Limites

Les ombres, la pluie, la nuit et les voitures mal cadrées peuvent tromper le système. Les masques sont à refaire si la caméra bouge. La commande `evaluer` mesure aussi la part de décisions qui changent quand on simule la nuit, une ombre ou un mauvais cadrage. Ces simulations ne remplacent pas de vraies images difficiles.

## Référence des données

Almeida, P., Oliveira, L. S., Silva Jr, E., Britto Jr, A., Koerich, A. _PKLot – A robust dataset for parking lot classification_. Expert Systems with Applications, 42(11), 4937-4949, 2015. Jeu de données sous licence CC BY 4.0.
