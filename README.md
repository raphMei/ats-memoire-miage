# Pipeline ATS — Mémoire M1 MIAGE Paris Nanterre

Pipeline Python d'évaluation objective des systèmes de tri automatique de
candidatures (Applicant Tracking Systems). Développé dans le cadre d'un mémoire
de Master 1 MIAGE.

## Prérequis

- Python 3.11+
- Tesseract OCR installé sur le système (`brew install tesseract tesseract-lang` sur macOS)
- Données linguistiques françaises pour Tesseract (incluses avec `tesseract-lang`)

## Installation

```bash
# 1. Cloner le dépôt
git clone <url-du-repo>
cd ats_pipeline

# 2. Créer et activer un environnement virtuel
python3.11 -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Télécharger le modèle SpaCy français
python -m spacy download fr_core_news_lg
```

## Structure du projet

```
ats_pipeline/
├── config.py              # Toutes les constantes du projet
├── requirements.txt       # Dépendances avec versions épinglées
├── PROGRESS.md            # Journal d'avancement phase par phase
├── data/
│   ├── cvs/               # CV fictifs au format PDF (à placer ici)
│   ├── kaggle/            # Dataset Kaggle (à télécharger séparément)
│   └── offres/            # Offres d'emploi de test (format texte)
├── src/
│   ├── extraction/        # Phase 1 — Extraction texte PDF
│   ├── nlp_ner/           # Phase 2 — NER et structuration
│   ├── normalisation/     # Phase 3 — Normalisation
│   ├── matching/          # Phase 4 — Scoring et matching
│   ├── evaluation/        # Phase 5 — Tests d'évaluation
│   └── utils/             # Utilitaires partagés
├── tests/                 # Tests unitaires (miroir de src/)
├── scripts/               # Scripts de démonstration par phase
└── resultats/             # Sorties générées (figures, tableaux, rapports)
```

## Utilisation

Chaque phase dispose d'un script de démonstration autonome :

```bash
# Phase 1 — Extraction PDF
python scripts/demo_phase1.py

# Phase 2 — NER
python scripts/demo_phase2.py

# Phase 3 — Normalisation
python scripts/demo_phase3.py

# Phase 4 — Matching
python scripts/demo_phase4.py

# Phase 5 — Évaluation complète
python scripts/demo_phase5.py
```

## Tests

```bash
# Tous les tests
pytest tests/ -v

# Avec rapport de couverture
pytest tests/ -v --cov=src --cov-report=html
```

## Phases de développement

Voir [PROGRESS.md](PROGRESS.md) pour le détail de l'avancement.

## Références

- **SpaCy fr_core_news_lg** — modèle NER français
- **paraphrase-multilingual-MiniLM-L12-v2** — Sentence-BERT multilingue (Reimers & Gurevych, 2019)
- **BM25** — Robertson & Zaragoza (2009)
- Dataset Kaggle : Resume Dataset (gauravduttakiit)
