# Classification de l'occupation du sol par images satellites avec PyTorch

Classification d'images satellites **Sentinel-2** en **10 classes d'occupation du sol** sur le jeu de données **EuroSAT**, en comparant un réseau convolutif conçu de zéro et un **ResNet18 pré-entraîné** (transfer learning).

## Objectif

L'occupation du sol (forêt, zones résidentielles, cours d'eau, cultures…) est une information de base en géomatique : elle sert à l'aménagement du territoire, au suivi de l'environnement ou à l'analyse des espaces urbains. Ce projet montre comment automatiser cette classification à partir d'images satellites avec le deep learning.

## Données

- **EuroSAT** (RGB) : 27 000 images Sentinel-2 de 64 × 64 pixels, à 10 m de résolution
- **10 classes** : AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake
- Classes à peu près équilibrées (de 2 000 à 3 000 images par classe)
- Découpage aléatoire reproductible (graine fixée) : **80 % entraînement / 10 % validation / 10 % test**
- Normalisation avec les statistiques d'ImageNet, identique pour les deux modèles

## Méthode

### 1. CNN conçu de zéro

- 3 blocs **convolution + ReLU + max pooling** (32, 64 puis 128 filtres)
- Classifieur : couche dense de 256 neurones, **Dropout (0,5)**, puis 10 sorties
- Environ 2,2 millions de paramètres
- Optimiseur Adam, learning rate 1e-3, 10 epochs

### 2. ResNet18 pré-entraîné (transfer learning)

- Poids appris sur **ImageNet**
- Remplacement de la dernière couche (1 000 classes → 10 classes)
- **Fine-tuning** de l'ensemble du réseau avec un learning rate réduit (1e-4) pour préserver les représentations déjà apprises
- Environ 11,2 millions de paramètres, 3 epochs

### Protocole commun

- Fonction de perte : entropie croisée (`CrossEntropyLoss`)
- Sauvegarde du modèle de la **meilleure epoch sur la validation**
- Évaluation finale **une seule fois** sur l'ensemble de test

## Résultats

| Modèle | Précision test | Paramètres | Epochs | Durée d'entraînement (CPU) |
|---|---|---|---|---|
| CNN conçu de zéro | 91,26 % | 2,2 M | 10 | 22,7 min |
| ResNet18 pré-entraîné | **96,59 %** | 11,2 M | 3 | 18,5 min |

Le transfer learning divise le nombre d'erreurs par environ 2,5 (92 erreurs contre 236 sur 2 700 images de test). Le ResNet18 est plus lent par epoch, mais converge en beaucoup moins d'epochs grâce à son pré-entraînement.

### Matrices de confusion (ensemble de test)
<img width="1672" height="670" alt="image" src="https://github.com/user-attachments/assets/8bfdee5c-35e4-45f7-ba51-cb8f866830b8" />

![Matrices de confusion]

### Analyse des erreurs

Les deux modèles se trompent principalement sur les mêmes paires de classes :

- **Végétation herbacée et cultures permanentes** : textures végétales très proches à 10 m de résolution
- **Zones industrielles et résidentielles** : deux types de surfaces bâties, qui se distinguent surtout par la taille et l'organisation des bâtiments
- **Rivières et autoroutes** : structures linéaires étroites, de quelques pixels de large

Le fait que le ResNet18 commette les mêmes confusions (moins souvent) indique qu'elles sont en partie liées aux **limites des images RVB**, et pas seulement à la capacité du modèle.

## Limites et pistes d'amélioration

- **Utiliser les 13 bandes spectrales de Sentinel-2** (version multispectrale d'EuroSAT) : le proche infrarouge et des indices comme le NDVI devraient mieux séparer l'eau des routes et les différents types de végétation
- **Augmentation de données** (rotations, retournements) : une image satellite n'a pas d'orientation privilégiée
- Entraînement sur **GPU** avec davantage d'epochs
- Learning rates différenciés pour le ResNet (plus élevé pour la nouvelle couche de sortie)
- Passer de la classification de tuiles à la **segmentation sémantique** pour produire une carte d'occupation du sol pixel par pixel

## Exécution

Le notebook est conçu pour **Google Colab** (le GPU est recommandé mais pas obligatoire). Le jeu de données EuroSAT est téléchargé automatiquement via `torchvision`.

1. Ouvrir le notebook dans Google Colab
2. Exécuter les cellules dans l'ordre

## Technologies

Python · PyTorch · torchvision · scikit-learn · pandas · Matplotlib
