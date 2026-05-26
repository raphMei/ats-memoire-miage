# PROGRESS — Pipeline ATS (Mémoire M1 MIAGE)

## Statut global

| Phase | Intitulé | Statut |
|-------|----------|--------|
| Init  | Structure du projet | ✅ Terminé |
| 1 | Extraction texte depuis PDF | ✅ Terminé |
| 2 | Traitement linguistique et NER | 🔒 Verrouillée |
| 3 | Normalisation des données | 🔒 Verrouillée |
| 4 | Matching candidat-offre | 🔒 Verrouillée |
| 5 | Protocole d'évaluation à quatre tests | 🔒 Verrouillée |

---

## Initialisation (26/05/2026)

### Ce qui a été fait
- Création de la structure complète de dossiers (`src/`, `tests/`, `scripts/`, `data/`, `resultats/`)
- `requirements.txt` avec versions épinglées pour reproductibilité
- `config.py` centralisé avec toutes les constantes du projet (chemins, seuils, lexiques, listes de prénoms)
- `README.md` avec instructions d'installation et de lancement
- `.gitignore` adapté (exclusion des données volumineuses et des PDF de CV)
- Fichiers `__init__.py` créés dans chaque module

### Décisions techniques
- **pathlib** partout : pas de `os.path`, compatibilité macOS/Linux/Windows garantie
- **config.py unique** : toutes les magic values en un seul endroit, facile à modifier pour calibrer les seuils d'évaluation
- **versions épinglées** dans `requirements.txt` pour reproductibilité exacte du mémoire
- **Lexique de 60+ compétences** et **30+ synonymes** pré-remplis dans `config.py` dès l'init pour que les phases 2 et 3 puissent les enrichir progressivement

### Prochaine étape
Déposer les CV fictifs au format PDF dans `data/cvs/` puis valider le lancement de la Phase 1.

---

## Phase 1 — Extraction de texte depuis PDF (26/05/2026)

### Objectif
Extraire le contenu textuel d'un CV PDF qu'il soit natif ou scanné, avec bascule
automatique sur l'OCR si une page contient moins de `SEUIL_CHARS_PAGE_NATIVE` (50) caractères.

### Fichiers créés
| Fichier | Rôle |
|---------|------|
| `src/extraction/pdf_reader.py` | Module principal : `extraire_texte()`, `_extraire_page_native()`, `_extraire_page_ocr()`, `ErreurExtraction` |
| `tests/extraction/test_pdf_reader.py` | 9 tests unitaires (3 classes) |
| `scripts/demo_phase1.py` | Script de démo avec rapport tabulaire et aperçu |

### Résultats sur les 6 CV de démonstration
| CV | Caractères | Durée |
|----|-----------|-------|
| CV1_Carlos_Garcia_DataEngineer.pdf | 1 960 | 30 ms |
| CV2_Carlos_Garcia_2colonnes.pdf | 1 008 | 17 ms |
| CV3_Alice_Dupont_DataEngineer.pdf | 1 528 | 23 ms |
| CV4_Bob_Martin_DevPython_Junior.pdf | 1 284 | 21 ms |
| CV5_Fatima_Benali_Reconversion_Data.pdf | 1 829 | 33 ms |
| CV6_Thomas_Bernard_DataEngineer_BIAIS.pdf | 1 639 | 25 ms |

**Total : 6/6 succès, 9 248 chars, ~150 ms**

### Décisions techniques
- **pdfplumber comme extraction primaire** : meilleure fidélité que PyMuPDF sur les PDF natifs ; l'API page-par-page permet la bascule fine.
- **pytesseract en secours page par page** : on ne passe en OCR que pour les pages insuffisantes, ce qui préserve la qualité sur les PDF mixtes (pages natives + pages scannées).
- **`PdfminerException` importée depuis `pdfplumber.utils.exceptions`** : la version 0.11.x a réorganisé les exceptions ; l'import direct évite l'`AttributeError` sur `pdfplumber.exceptions`.
- **Choix du "meilleur des deux"** : sur les pages limites (quelques chars natifs + OCR), on garde le texte le plus long plutôt que d'écraser systématiquement.

### Limites identifiées
- **CV2 (2 colonnes) : seulement 1 008 chars** extraits vs ~1 900 pour le même contenu en 1 colonne. pdfplumber lit les colonnes dans l'ordre de flux du PDF, ce qui peut fusionner ou tronquer du texte. La Phase 2 (NER) devra être robuste à ce bruit ; en Phase 5 Test T2 ce delta sera mesuré précisément.
- **OCR non testée sur PDF scannés réels** : les CV fournis sont tous natifs. La bascule OCR a été validée par mock ; un test sur vrai scan confirmerait le comportement.

---

<!-- Les phases suivantes seront documentées ici au fur et à mesure -->
