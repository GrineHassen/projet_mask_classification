# -*- coding: utf-8 -*-
"""
=====================================================================
PROJET : Étude comparative de modèles CNN pour la classification d'images
Dataset : Face Mask Classification (with mask / without mask)
Matière : Apprentissage profond - FSS Sfax - I2
=====================================================================

ÉTAPE 1 : Chargement et prétraitement des données

Installation (une seule fois) :
    pip install tensorflow matplotlib numpy

Organisation attendue à la racine du projet :

    mon_projet/
    ├── projet_cnn_face_mask.py      <- ce fichier
    └── dataset/                     <- le dossier téléchargé (nom modifiable : DATA_DIR)
        ├── train224/
        │   ├── face/                (sans masque)
        │   └── maskface/            (avec masque)
        └── test224/
            ├── face/
            └── maskface/

Les noms exacts des dossiers peuvent varier (train, Train, train224...).
Le script détecte automatiquement les dossiers dont le nom COMMENCE par
"train", "val" ou "test".
Si ta structure est différente, regarde l'affichage de "explorer_structure()"
et adapte DATA_DIR.
"""

import os
import random

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------
# 0. PARAMÈTRES GLOBAUX (à modifier ici uniquement)
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # racine du projet
DATA_DIR = os.path.join(BASE_DIR, "dataset")           # dossier du dataset
FIG_DIR = os.path.join(BASE_DIR, "figures")            # figures pour la présentation

IMG_SIZE = (128, 128)   # taille d'entrée commune à tous les modèles
BATCH_SIZE = 32         # nombre d'images par lot
VAL_SPLIT = 0.2         # 20 % du train réservés à la validation (si pas de dossier Validation)
SEED = 42               # graine : garantit des résultats reproductibles

os.makedirs(FIG_DIR, exist_ok=True)

# Reproductibilité : mêmes tirages aléatoires à chaque exécution
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# Noms affichés dans les figures (les dossiers s'appellent 'face' et 'maskface').
# Ordre alphabétique des dossiers : face = 0 (sans masque), maskface = 1 (avec masque)
NOMS_AFFICHAGE = {"face": "Sans masque", "maskface": "Avec masque"}


def joli(nom_classe):
    """Retourne un nom lisible pour une classe (ou le nom du dossier sinon)."""
    return NOMS_AFFICHAGE.get(nom_classe, nom_classe)


# ---------------------------------------------------------------------
# 1. EXPLORATION DE LA STRUCTURE DES DOSSIERS
# ---------------------------------------------------------------------
def explorer_structure(racine=DATA_DIR, profondeur_max=3):
    """Affiche l'arborescence du dataset avec le nombre d'images par dossier.
    Utile pour vérifier que le dataset est bien au bon endroit."""
    if not os.path.isdir(racine):
        raise FileNotFoundError(
            f"Dossier introuvable : {racine}\n"
            "Place le dataset décompressé à la racine du projet et ajuste DATA_DIR."
        )
    for dossier, _, fichiers in os.walk(racine):
        niveau = dossier.replace(racine, "").count(os.sep)
        if niveau <= profondeur_max:
            nb_img = sum(f.lower().endswith(EXTENSIONS) for f in fichiers)
            print(f"{'    ' * niveau}{os.path.basename(dossier)}/  ({nb_img} images)")


def trouver_dossier(parent, prefixes):
    """Cherche un sous-dossier dont le nom COMMENCE par l'un des préfixes
    (sans tenir compte des majuscules). Ex: 'train', 'Train', 'train224'
    correspondent tous au préfixe 'train'. Retourne None si absent."""
    for nom in sorted(os.listdir(parent)):
        chemin = os.path.join(parent, nom)
        if os.path.isdir(chemin) and nom.lower().startswith(tuple(prefixes)):
            return chemin
    return None


def detecter_dossiers(racine=DATA_DIR):
    """Détecte les dossiers train / validation / test.
    Si le dataset est enveloppé dans un seul dossier (ex: dataset/dataset/Train),
    on descend automatiquement d'un niveau."""
    train = trouver_dossier(racine, ("train",))
    if train is None:
        sous_dossiers = [d for d in os.listdir(racine)
                         if os.path.isdir(os.path.join(racine, d))]
        if len(sous_dossiers) == 1:
            return detecter_dossiers(os.path.join(racine, sous_dossiers[0]))
        raise FileNotFoundError("Dossier 'Train' introuvable. Vérifie DATA_DIR.")

    val = trouver_dossier(racine, ("val",))
    test = trouver_dossier(racine, ("test",))
    if test is None:
        raise FileNotFoundError("Dossier 'Test' introuvable. Vérifie DATA_DIR.")
    return train, val, test


# ---------------------------------------------------------------------
# 2. CHARGEMENT DES DONNÉES
# ---------------------------------------------------------------------
def charger_donnees():
    """Charge les ensembles train / validation / test sous forme de tf.data.Dataset.

    - Les images sont redimensionnées à IMG_SIZE.
    - Les étiquettes sont binaires (0 / 1) car on a 2 classes.
    - Les classes sont déduites des noms de sous-dossiers (ordre alphabétique).
    """
    train_dir, val_dir, test_dir = detecter_dossiers()
    print("Train :", train_dir)
    print("Val   :", val_dir if val_dir else "(absent -> split 80/20 du train)")
    print("Test  :", test_dir)

    options = dict(image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="binary")

    if val_dir is not None:
        # Le dataset fournit déjà un ensemble de validation
        train_ds = keras.utils.image_dataset_from_directory(
            train_dir, shuffle=True, seed=SEED, **options)
        val_ds = keras.utils.image_dataset_from_directory(
            val_dir, shuffle=False, **options)
    else:
        # Sinon : 80 % entraînement / 20 % validation (même graine pour les deux)
        train_ds = keras.utils.image_dataset_from_directory(
            train_dir, validation_split=VAL_SPLIT, subset="training",
            seed=SEED, **options)
        val_ds = keras.utils.image_dataset_from_directory(
            train_dir, validation_split=VAL_SPLIT, subset="validation",
            seed=SEED, **options)

    # shuffle=False pour le test : l'ordre reste fixe, indispensable pour la
    # matrice de confusion et le rapport de classification (étape 5)
    test_ds = keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **options)

    class_names = train_ds.class_names
    print("Classes :", class_names)
    return train_ds, val_ds, test_ds, class_names


# ---------------------------------------------------------------------
# 3. ANALYSE DU DATASET (figures pour la présentation)
# ---------------------------------------------------------------------
def afficher_exemples(ds, class_names, nom_fichier="01_exemples_images.png"):
    """Grille 3x3 d'images avec leur étiquette  ->  slide 'Exemples d'images'."""
    plt.figure(figsize=(9, 9))
    for images, labels in ds.take(1):
        for i in range(9):
            plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(joli(class_names[int(labels[i])]))
            plt.axis("off")
    plt.suptitle("Exemples d'images du dataset", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, nom_fichier), dpi=150)
    plt.show()


def compter_images(ds, class_names):
    """Compte les images par classe dans un dataset (sans augmentation)."""
    compteur = np.zeros(len(class_names), dtype=int)
    for _, labels in ds:
        for etiquette in labels.numpy().flatten():
            compteur[int(etiquette)] += 1
    return compteur


def afficher_distribution(train_ds, val_ds, test_ds, class_names,
                          nom_fichier="02_distribution_classes.png"):
    """Diagramme en barres du nombre d'images par classe et par ensemble
    ->  slide 'Distribution des classes' + tableau de répartition."""
    ensembles = {"Train": train_ds, "Validation": val_ds, "Test": test_ds}
    resultats = {nom: compter_images(ds, class_names) for nom, ds in ensembles.items()}

    print("\n=== Répartition des images (à mettre dans le tableau de la slide) ===")
    for nom, c in resultats.items():
        detail = ", ".join(f"{joli(cl)}: {n}" for cl, n in zip(class_names, c))
        print(f"{nom:<11} total = {c.sum():<5} ({detail})")

    x = np.arange(len(class_names))
    largeur = 0.25
    plt.figure(figsize=(8, 5))
    for i, (nom, c) in enumerate(resultats.items()):
        barres = plt.bar(x + i * largeur, c, largeur, label=nom)
        plt.bar_label(barres)
    plt.xticks(x + largeur, [joli(c) for c in class_names])
    plt.ylabel("Nombre d'images")
    plt.title("Distribution des classes par ensemble")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, nom_fichier), dpi=150)
    plt.show()
    return resultats


# ---------------------------------------------------------------------
# 4. PRÉTRAITEMENT : NORMALISATION + AUGMENTATION
# ---------------------------------------------------------------------
# Normalisation : pixels [0, 255] -> [0, 1]
# Pourquoi ? Des valeurs petites et homogènes stabilisent le gradient et
# accélèrent la convergence.
normalisation = layers.Rescaling(1.0 / 255)

# Augmentation de données : transformations aléatoires appliquées UNIQUEMENT
# pendant l'entraînement. Elle crée de la variété artificielle et réduit le
# surapprentissage (overfitting).
#
# Remarque : cet objet sera inséré au début des modèles (étape 2).
# Les couches Random* sont automatiquement désactivées en validation/test/predict.
augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),   # miroir gauche-droite (un visage reste un visage)
    layers.RandomRotation(0.1),        # rotation d'environ ±36°
    layers.RandomZoom(0.1),            # zoom avant/arrière de ±10 %
    layers.RandomContrast(0.1),        # variation de contraste (éclairages différents)
], name="augmentation")


def appliquer_normalisation(train_ds, val_ds, test_ds):
    """Applique la normalisation puis optimise le pipeline de données.
    cache()    : garde les images en mémoire après la 1re époque (plus rapide)
    prefetch() : prépare le lot suivant pendant que le GPU/CPU calcule"""
    auto = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (normalisation(x), y)).cache().prefetch(auto)
    val_ds = val_ds.map(lambda x, y: (normalisation(x), y)).cache().prefetch(auto)
    test_ds = test_ds.map(lambda x, y: (normalisation(x), y)).cache().prefetch(auto)
    return train_ds, val_ds, test_ds


def afficher_augmentation(ds, nom_fichier="03_augmentation.png"):
    """Montre une même image transformée plusieurs fois (slide 'Augmentation')."""
    for images, _ in ds.take(1):
        image = images[0:1]  # une seule image, déjà normalisée dans [0, 1]
        plt.figure(figsize=(9, 9))
        plt.subplot(3, 3, 1)
        plt.imshow(image[0].numpy())
        plt.title("Originale")
        plt.axis("off")
        for i in range(2, 10):
            transformee = augmentation(image, training=True)
            plt.subplot(3, 3, i)
            plt.imshow(np.clip(transformee[0].numpy(), 0, 1))
            plt.title(f"Augmentée {i - 1}")
            plt.axis("off")
        plt.suptitle("Effet de l'augmentation de données", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, nom_fichier), dpi=150)
        plt.show()


# =====================================================================
# ÉTAPE 2 : PROPOSITION DE MODÈLES (3 architectures CNN)
# =====================================================================
# Les trois modèles :
#   - reçoivent des images 128x128x3 déjà normalisées dans [0, 1]
#   - contiennent l'augmentation de données comme première couche
#     (active seulement à l'entraînement)
#   - se terminent par 1 neurone sigmoïde : probabilité d'avoir un masque
#     (classe 1 = 'maskface', classe 0 = 'face')
#
# Le compile() (optimiseur, perte) et l'entraînement viennent à l'étape 3.
INPUT_SHAPE = IMG_SIZE + (3,)


# ---------------------------------------------------------------------
# MODÈLE 1 : CNN simple (modèle de base / baseline)
# ---------------------------------------------------------------------
def construire_modele_1_cnn_simple():
    """3 blocs [Convolution -> MaxPooling], puis Flatten + couche dense.
    Architecture classique, rapide à entraîner : sert de point de référence."""
    return keras.Sequential([
        layers.Input(shape=INPUT_SHAPE),
        augmentation,

        # Bloc 1 : détecte des motifs simples (bords, contours)
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),              # 128x128 -> 64x64

        # Bloc 2 : combine les motifs (textures, coins)
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),              # 64x64 -> 32x32

        # Bloc 3 : motifs complexes (formes de bouche, nez, tissu du masque)
        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),              # 32x32 -> 16x16

        # Classification
        layers.Flatten(),                   # 16*16*128 = 32768 valeurs
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),                # éteint 50 % des neurones : anti-surapprentissage
        layers.Dense(1, activation="sigmoid"),
    ], name="Modele_1_CNN_simple")


# ---------------------------------------------------------------------
# MODÈLE 2 : CNN amélioré (double convolution + BatchNorm + GAP)
# ---------------------------------------------------------------------
def bloc_conv(x, filtres):
    """Bloc réutilisable : 2 x [Conv -> BatchNorm -> ReLU], puis MaxPooling."""
    for _ in range(2):
        x = layers.Conv2D(filtres, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)   # stabilise et accélère l'apprentissage
        x = layers.Activation("relu")(x)
    return layers.MaxPooling2D()(x)


def construire_modele_2_cnn_bn():
    """Plus profond que le modèle 1. Utilise :
    - BatchNormalization : activations normalisées dans chaque couche
    - GlobalAveragePooling : remplace Flatten, beaucoup moins de paramètres
    - Dropout : régularisation"""
    entree = keras.Input(shape=INPUT_SHAPE)
    x = augmentation(entree)
    x = bloc_conv(x, 32)                    # 128 -> 64
    x = bloc_conv(x, 64)                    # 64  -> 32
    x = bloc_conv(x, 128)                   # 32  -> 16
    x = layers.GlobalAveragePooling2D()(x)  # 16x16x128 -> 128 valeurs (moyenne par filtre)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    sortie = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(entree, sortie, name="Modele_2_CNN_BatchNorm")


# ---------------------------------------------------------------------
# MODÈLE 3 : Transfer learning avec MobileNetV2 (pré-entraîné sur ImageNet)
# ---------------------------------------------------------------------
def construire_modele_3_mobilenet():
    """Réutilise un réseau déjà entraîné sur ImageNet (1,4 million d'images).
    La base est GELÉE (non entraînée) : seule la nouvelle tête de classification
    apprend. Très efficace avec peu de données et sur CPU.
    Remarque : les poids ImageNet sont téléchargés au 1er lancement (internet requis)."""
    base = keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE, include_top=False, weights="imagenet")
    base.trainable = False                  # on gèle tous les poids pré-entraînés

    entree = keras.Input(shape=INPUT_SHAPE)
    x = augmentation(entree)
    # MobileNetV2 attend des pixels dans [-1, 1] ; nos images sont dans [0, 1]
    x = layers.Rescaling(scale=2.0, offset=-1.0)(x)
    x = base(x, training=False)             # training=False : garde BatchNorm en mode inférence
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    sortie = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(entree, sortie, name="Modele_3_MobileNetV2")


# ---------------------------------------------------------------------
# MODÈLE 4 : Mini-ResNet (connexions résiduelles) + optimiseur différent (SGD)
# ---------------------------------------------------------------------
def bloc_residuel(x, filtres):
    """Bloc résiduel : sortie = F(x) + raccourci(x).
    F(x) = Conv(stride 2) -> BN -> ReLU -> Conv -> BN.
    Le raccourci (Conv 1x1) adapte x à la nouvelle taille/profondeur pour pouvoir
    additionner. Les connexions résiduelles facilitent la propagation du gradient
    et permettent d'entraîner des réseaux plus profonds (idée de ResNet)."""
    raccourci = layers.Conv2D(filtres, 1, strides=2, padding="same", use_bias=False)(x)
    raccourci = layers.BatchNormalization()(raccourci)

    x = layers.Conv2D(filtres, 3, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filtres, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Add()([x, raccourci])         # addition résiduelle
    return layers.Activation("relu")(x)


def construire_modele_4_mini_resnet():
    """Architecture différente des modèles 1 et 2 (connexions résiduelles).
    Entraîné avec SGD + momentum (voir creer_optimiseur) au lieu d'Adam."""
    entree = keras.Input(shape=INPUT_SHAPE)
    x = augmentation(entree)
    # Entrée du réseau : une convolution qui réduit déjà la taille (128 -> 64)
    x = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = bloc_residuel(x, 64)                 # 64 -> 32
    x = bloc_residuel(x, 128)                # 32 -> 16
    x = bloc_residuel(x, 256)                # 16 -> 8
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    sortie = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(entree, sortie, name="Modele_4_Mini_ResNet")


# ---------------------------------------------------------------------
# OPTIMISEURS : un optimiseur par modèle (utilisés à l'étape 3 : compile())
# ---------------------------------------------------------------------
# Adam : taux d'apprentissage adaptatif par paramètre, converge vite, peu de réglages.
# SGD + momentum (Nesterov) : mise à jour plus "brute" mais souvent meilleure
#   généralisation ; demande un bon taux d'apprentissage (0.01 ici).
OPTIMISEUR_PAR_MODELE = {
    "Modele_1_CNN_simple":    "adam",
    "Modele_2_CNN_BatchNorm": "adam",
    "Modele_3_MobileNetV2":   "adam",
    "Modele_4_Mini_ResNet":   "sgd",
}


def creer_optimiseur(nom_modele):
    """Retourne un NOUVEL optimiseur adapté au modèle (à passer à model.compile)."""
    choix = OPTIMISEUR_PAR_MODELE[nom_modele]
    if choix == "adam":
        return keras.optimizers.Adam(learning_rate=1e-3)
    return keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)


# ---------------------------------------------------------------------
# OUTILS : schémas et tableau récapitulatif des modèles
# ---------------------------------------------------------------------
def sauver_schema(modele):
    """Sauvegarde un schéma de l'architecture (figure pour la présentation).
    Nécessite : pip install pydot  ET  Graphviz installé sur le système.
    Si ce n'est pas disponible, on ignore simplement (voir model.summary())."""
    chemin = os.path.join(FIG_DIR, f"architecture_{modele.name}.png")
    try:
        keras.utils.plot_model(modele, to_file=chemin, show_shapes=True,
                               show_layer_names=True, dpi=110)
        print(f"Schéma sauvegardé : {chemin}")
    except Exception as e:
        print(f"(Schéma ignoré pour {modele.name} : {type(e).__name__})")


def resume_modeles(modeles):
    """Tableau récapitulatif : nombre de paramètres de chaque modèle
    ->  tableau de la slide 'Comparaison des architectures'."""
    lignes = []
    for m in modeles:
        total = m.count_params()
        entrainables = sum(int(np.prod(w.shape)) for w in m.trainable_weights)
        lignes.append((m.name, total, entrainables, total - entrainables))

    print("\n=== Récapitulatif des modèles ===")
    print(f"{'Modèle':<28}{'Total':>12}{'Entraînables':>16}{'Gelés':>12}")
    for nom, t, e, g in lignes:
        print(f"{nom:<28}{t:>12,}{e:>16,}{g:>12,}")


# ---------------------------------------------------------------------
# PROGRAMME PRINCIPAL (ÉTAPES 1 ET 2)
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("TensorFlow", tf.__version__)
    print("GPU détecté :", tf.config.list_physical_devices("GPU") or "aucun (CPU)")

    print("\n--- 1. Structure du dataset ---")
    explorer_structure()

    print("\n--- 2. Chargement ---")
    train_ds, val_ds, test_ds, class_names = charger_donnees()

    print("\n--- 3. Analyse (figures sauvegardées dans /figures) ---")
    afficher_exemples(train_ds, class_names)
    afficher_distribution(train_ds, val_ds, test_ds, class_names)

    print("\n--- 4. Prétraitement ---")
    train_ds, val_ds, test_ds = appliquer_normalisation(train_ds, val_ds, test_ds)
    afficher_augmentation(train_ds)

    print("\n--- 5. Construction des modèles (étape 2) ---")
    modeles = [
        construire_modele_1_cnn_simple(),
        construire_modele_2_cnn_bn(),
        construire_modele_3_mobilenet(),
    ]
    for modele in modeles:
        modele.summary()        # détail couche par couche
        sauver_schema(modele)   # figure (si pydot + Graphviz disponibles)
    resume_modeles(modeles)

    print("\nÉtapes 1 et 2 terminées. Envoie-moi l'affichage de la console et "
          "dis-moi 'étape suivante' quand tu es prêt.")

    # ==================================================================
    # POUR LA PRÉSENTATION (étape 1)
    # ==================================================================
    # À DIRE :
    #  - Dataset Face Mask : classification binaire, ~9000 images,
    #    application : contrôle sanitaire (hôpitaux, aéroports, lieux publics).
    #  - Redimensionnement 128x128 : entrée uniforme, coût de calcul réduit.
    #  - Normalisation /255 : apprentissage plus stable et plus rapide.
    #  - Split 80/20 du train (si pas de validation fournie) : surveiller
    #    le surapprentissage ; le test reste intact jusqu'à l'évaluation finale.
    #  - Augmentation (flip, rotation, zoom, contraste) : meilleure généralisation,
    #    appliquée seulement à l'entraînement.
    #  - Équilibre des classes : commenter ce que montre ta figure 02.
    #
    # SLIDES À PRÉVOIR :
    #  1. Contexte et objectif
    #  2. Présentation du dataset (tableau de répartition)
    #  3. Exemples d'images           -> figures/01_exemples_images.png
    #  4. Distribution des classes    -> figures/02_distribution_classes.png
    #  5. Prétraitement (schéma : image -> 128x128 -> /255 -> split)
    #  6. Augmentation de données     -> figures/03_augmentation.png
    # ==================================================================

    # ==================================================================
    # POUR LA PRÉSENTATION (étape 2)
    # ==================================================================
    # À DIRE :
    #  - Nous avons conçu 3 architectures de complexité croissante pour
    #    comparer l'effet de la profondeur, de la régularisation et du
    #    transfert d'apprentissage.
    #  - Modèle 1 (baseline) : 3 blocs Conv+Pool puis Flatten et Dense.
    #    Simple et rapide, mais beaucoup de paramètres dans la couche dense
    #    (risque de surapprentissage).
    #  - Modèle 2 : double convolution par bloc, BatchNormalization,
    #    GlobalAveragePooling à la place de Flatten, Dropout.
    #    Plus profond, plus stable, bien moins de paramètres.
    #  - Modèle 3 : MobileNetV2 pré-entraîné sur ImageNet, base gelée,
    #    seule la tête est entraînée. Réutilise des connaissances déjà
    #    apprises : bon résultat avec peu de données et peu de calcul.
    #  - Sortie commune : 1 neurone sigmoïde (probabilité de porter un masque).
    #
    # SLIDES À PRÉVOIR :
    #  1. Vue d'ensemble : pourquoi 3 modèles (baseline / amélioré / transfert)
    #  2. Modèle 1 : schéma + rôle de chaque couche (Conv, Pool, Dense, Dropout)
    #  3. Modèle 2 : schéma + BatchNorm, GAP expliqués
    #  4. Modèle 3 : schéma + principe du transfer learning (base gelée + tête)
    #  5. Tableau comparatif : nb de couches, nb de paramètres, techniques
    # ==================================================================
