# 🤟 Sign Language Reader

Système complet de lecture de la langue des signes en temps réel avec interface web locale.

---

## 📁 Structure du projet

```
sign_language_reader/
├── app.py                    ← Serveur Flask (site local)
├── inference_classifier.py   ← Version standalone (sans web)
├── data_collecting_v2.py     ← Collecte des images d'entraînement
├── dataset_v2.py             ← Génération du dataset (landmarks)
├── train_classifier.py       ← Entraînement du modèle
├── requirements.txt
├── models/
│   └── model.p               ← Modèle RandomForest entraîné
├── data/
│   └── data.pickle           ← Dataset des landmarks
├── Data/                     ← Images brutes (créé par data_collecting)
│   ├── A/
│   ├── B/
│   └── ...
└── templates/
    ├── index.html            ← Page détection temps réel
    └── dictionary.html       ← Page dictionnaire / pratique
```

---

## 🚀 Lancement du site local

### 1. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 2. Lancer le serveur

```bash
python app.py
```

### 3. Ouvrir le navigateur

```
http://localhost:5000
```

---

## 🌐 Pages disponibles

### `/` — Détection temps réel
- Flux webcam en direct
- Détection et stabilisation de chaque lettre
- Concaténation automatique en mots et phrases
- Gestion de l'espace via la posture `_`
- Touches : `R` = reset, `Backspace` = effacer, `Ctrl+C` = copier

### `/dictionary` — Dictionnaire & pratique
- Saisir une lettre ou un mot → voir la séquence de signes
- Activer la caméra pour pratiquer chaque signe
- Feedback ✓/✗ en temps réel
- Navigation automatique à la lettre suivante quand le signe est validé

---

## 🔄 Réentraîner le modèle

### Étape 1 — Collecter des images

```bash
python data_collecting_v2.py
```
Appuyez sur `q` quand vous êtes prêt pour chaque lettre.

### Étape 2 — Créer le dataset

```bash
python dataset_v2.py
```

### Étape 3 — Entraîner le modèle

```bash
python train_classifier.py
```

---

## ⚙️ Paramètres de détection (app.py)

| Paramètre | Valeur par défaut | Description |
|-----------|-------------------|-------------|
| `CONFIRMATION_FRAMES` | 20 | Frames consécutives pour confirmer une lettre |
| `COOLDOWN_SECONDS` | 1.0 | Pause minimale entre deux lettres |
| `SPACE_LABEL` | `_` | Label de la posture espace |

---

## 🔧 Ajouter de nouvelles lettres

1. Ajouter le label dans `data_collecting_v2.py` → liste `labels`
2. Collecter les images : `python data_collecting_v2.py`
3. Recréer le dataset : `python dataset_v2.py`
4. Réentraîner : `python train_classifier.py`
5. Ajouter la description dans `templates/dictionary.html` → dict `SIGN_DESC`

---

## 📦 Dépendances

- Flask + Flask-SocketIO (site web temps réel)
- MediaPipe (détection des landmarks de la main)
- OpenCV (traitement vidéo)
- scikit-learn (modèle RandomForest)
- NumPy
