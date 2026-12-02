# Cartographie de l'occupation du sol par deep learning avec PyTorch

Projet en deux parties sur des images de télédétection :

1. **Classification** d'images satellites Sentinel-2 en 10 classes d'occupation du sol (jeu de données **EuroSAT**), en comparant un réseau convolutif conçu de zéro et un **ResNet18 pré-entraîné**.
2. **Segmentation sémantique** d'orthophotos aériennes, pixel par pixel, en 5 classes (bâtiments, boisements, eau, routes, autre), avec un **U-Net à encodeur ResNet18 pré-entraîné** (jeu de données **LandCover.ai**).

## Objectif

L'occupation du sol est une information de base en géomatique : elle sert à l'aménagement du territoire, au suivi de l'environnement ou à l'analyse des espaces urbains. Ce projet montre deux niveaux d'automatisation :

- la **classification** attribue une étiquette à une image entière (« cette zone est une forêt ») ;
- la **segmentation** attribue une étiquette à chaque pixel, ce qui produit directement une **carte d'occupation du sol** exploitable dans un SIG.

## Structure du dépôt

| Fichier | Contenu |
|---|---|
| `1_classification_eurosat.ipynb` | Partie 1 : classification EuroSAT, CNN maison contre ResNet18 |
| `2_segmentation_landcoverai.ipynb` | Partie 2 : segmentation LandCover.ai avec un U-Net |
| `matrices_confusion.png` | Matrices de confusion de la partie 1 |

---

## Partie 1 : classification d'images satellites (EuroSAT)

### Données

- **EuroSAT** (RGB) : 27 000 images Sentinel-2 de 64 × 64 pixels, à 10 m de résolution
- **10 classes** : AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake
- Classes à peu près équilibrées (de 2 000 à 3 000 images par classe)
- Découpage aléatoire reproductible : **80 % entraînement / 10 % validation / 10 % test**
- Normalisation avec les statistiques d'ImageNet, identique pour les deux modèles

### Méthode

**CNN conçu de zéro**
- 3 blocs convolution + ReLU + max pooling (32, 64 puis 128 filtres)
- Couche dense de 256 neurones, Dropout (0,5), puis 10 sorties
- Environ 2,2 millions de paramètres, Adam (learning rate 1e-3), 10 epochs

**ResNet18 pré-entraîné (transfer learning)**
- Poids appris sur ImageNet, dernière couche remplacée (1 000 → 10 classes)
- Fine-tuning de tout le réseau avec un learning rate réduit (1e-4), pour préserver les représentations déjà apprises
- Environ 11,2 millions de paramètres, 3 epochs

Pour les deux modèles : entropie croisée, sauvegarde de la meilleure epoch sur la validation, évaluation finale unique sur le test.

### Résultats

| Modèle | Précision test | Paramètres | Epochs | Durée d'entraînement (CPU) |
|---|---|---|---|---|
| CNN conçu de zéro | 91,26 % | 2,2 M | 10 | 22,7 min |
| ResNet18 pré-entraîné | **96,59 %** | 11,2 M | 3 | 18,5 min |

Le transfer learning divise le nombre d'erreurs par environ 2,5 (92 erreurs contre 236 sur 2 700 images de test). Le ResNet18 est plus lent par epoch, mais converge en beaucoup moins d'epochs grâce à son pré-entraînement.

Matrices de confusion<img width="1727" height="740" alt="image" src="https://github.com/user-attachments/assets/78838253-83d7-403d-9448-c318bba74c8b" />


### Analyse des erreurs

Les deux modèles se trompent principalement sur les mêmes paires de classes :

- **Végétation herbacée et cultures permanentes** : textures végétales très proches à 10 m de résolution
- **Zones industrielles et résidentielles** : deux types de surfaces bâties, qui se distinguent surtout par la taille et l'organisation des bâtiments
- **Rivières et autoroutes** : structures linéaires étroites, de quelques pixels de large

Le fait que le ResNet18 commette les mêmes confusions (moins souvent) indique qu'elles sont en partie liées aux **limites des images RVB**, et pas seulement à la capacité du modèle.

---

## Partie 2 : segmentation sémantique d'orthophotos (LandCover.ai)

### Données

- **LandCover.ai** : orthophotos aériennes de Pologne à très haute résolution (25 à 50 cm), découpées en tuiles de 512 × 512 pixels
- **5 classes** : Autre, Bâtiment, Boisement, Eau, Route
- Découpage officiel entraînement / validation / test du jeu de données
- Pour un entraînement sur CPU : sous-ensemble de **1 000 tuiles d'entraînement, 200 de validation et 400 de test**, réduites à 128 × 128 pixels
- Images redimensionnées par interpolation bilinéaire, masques par **plus proche voisin**, pour ne pas créer de valeurs de classe inexistantes

### Méthode

- **U-Net** avec un **encodeur ResNet18 pré-entraîné sur ImageNet** (bibliothèque `segmentation_models_pytorch`)
- L'encodeur extrait les caractéristiques de l'image ; le décodeur reconstruit un masque à pleine résolution ; les *skip connections* transmettent les détails fins (contours des bâtiments et des routes)
- Entropie croisée calculée pixel par pixel, Adam (learning rate 3e-4, un compromis entre l'encodeur pré-entraîné et le décodeur initialisé aléatoirement), 6 epochs
- Sauvegarde du modèle ayant le meilleur **mIoU** sur la validation

### Métrique : l'IoU (Intersection over Union)

Pour chaque classe, l'IoU mesure le recouvrement entre le masque prédit et le vrai masque (intersection divisée par l'union). Contrairement à la précision pixel par pixel, il n'est pas faussé par les classes majoritaires. Le **mIoU** est la moyenne des IoU des 5 classes.

### Résultats

| Epoch | Loss d'entraînement | mIoU validation |
|---|---|---|
| 1 | 0,912 | 0,320 |
| 2 | 0,551 | 0,332 |
| 3 | 0,441 | **0,439** (meilleur modèle, conservé) |
| 4 | 0,377 | 0,421 |
| 5 | 0,390 | 0,378 |
| 6 | 0,398 | 0,430 |

**Meilleur mIoU en validation : 0,439**, atteint à la 3ᵉ epoch. Durée d'entraînement : 24,5 min sur CPU.

### Analyse

Ce résultat constitue une **première base de référence**, obtenue dans un cadre volontairement contraint (CPU, environ 10 % des tuiles d'entraînement, résolution divisée par 4, 6 epochs). Plusieurs observations orientent les améliorations :

- **L'entraînement devient instable après la 4ᵉ epoch** : la loss d'entraînement remonte légèrement et le mIoU de validation fluctue. Le learning rate est probablement trop élevé pour cette phase ; une **diminution progressive du learning rate** (scheduler) devrait stabiliser l'apprentissage. La sauvegarde du meilleur modèle sur la validation permet de conserver la version de la 3ᵉ epoch.
- **Le déséquilibre des classes** pèse sur les classes fines comme les routes et les bâtiments : elles n'occupent qu'une petite part des pixels, et le modèle les voit beaucoup moins pendant l'entraînement.
- **La réduction de résolution** (512 → 128 pixels) fait perdre les objets fins : une route de quelques mètres de large ne couvre plus que 1 ou 2 pixels.

---

## Limites et pistes d'amélioration

- **Utiliser les 13 bandes spectrales de Sentinel-2** (version multispectrale d'EuroSAT) : le proche infrarouge et des indices comme le NDVI devraient mieux séparer l'eau des routes et les différents types de végétation
- **Augmentation de données** (rotations, retournements) : une image vue du ciel n'a pas d'orientation privilégiée
- **Entraînement sur GPU** : plus d'epochs, toutes les tuiles de LandCover.ai et leur pleine résolution
- **Scheduler de learning rate** pour stabiliser la fin de l'entraînement de la segmentation
- **Fonctions de perte adaptées au déséquilibre** (Dice loss, pondération des classes) pour améliorer la segmentation des routes et des bâtiments
- Learning rates différenciés entre les couches pré-entraînées et les nouvelles couches
- Appliquer le modèle de segmentation sur une orthophoto complète et exporter le masque en **raster géoréférencé** pour l'exploiter dans un SIG (QGIS)

## Exécution

Les notebooks sont conçus pour **Google Colab** (GPU recommandé mais pas obligatoire). Les jeux de données sont téléchargés automatiquement : EuroSAT via `torchvision`, LandCover.ai depuis sa version pré-découpée hébergée sur Hugging Face.

1. Ouvrir un notebook dans Google Colab
2. Exécuter les cellules dans l'ordre

## Technologies

Python · PyTorch · torchvision · segmentation-models-pytorch · scikit-learn · pandas · NumPy · Pillow · Matplotlib
