# PROGRESS — Pipeline ATS (Mémoire M1 MIAGE)

## Statut global

| Phase | Intitulé | Statut |
|-------|----------|--------|
| Init  | Structure du projet | ✅ Terminé |
| 1 | Extraction texte depuis PDF | ✅ Terminé |
| 2 | Traitement linguistique et NER | ✅ Terminé |
| 3 | Normalisation des données | ✅ Terminé |
| 4 | Matching candidat-offre | ✅ Terminé |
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

---

## Phase 2 — Traitement linguistique et NER (26/05/2026)

### Objectif
Transformer le texte brut (Phase 1) en `ProfilCandidat` structuré : nom, email,
téléphone, lieu, compétences, formations, expériences et langues.

### Fichiers créés
| Fichier | Rôle |
|---------|------|
| `src/nlp_ner/profil.py` | Dataclasses `ProfilCandidat`, `Experience`, `Formation` + sérialisation JSON |
| `src/nlp_ner/parser.py` | `extraire_entites()` — pipeline hybride SpaCy + regex + sections |
| `tests/nlp_ner/test_parser.py` | 33 tests unitaires (7 classes) |
| `scripts/demo_phase2.py` | Chaîne Phase 1 → Phase 2, sortie JSON + tableau terminal |

### Résultats sur les 6 CV
| CV | Nom extrait | Compétences | Expériences | Formations | Langues |
|----|-------------|-------------|-------------|------------|---------|
| CV1 Carlos Garcia | Carlos Garcia ✔ | 18 | 3 | 2 | 3 |
| CV2 Carlos Garcia 2 col. | Carlos Garcia ✔ | 15 | **0** ⚠ | 2 | 3 |
| CV3 Alice Dupont | Alice Dupont Data En. ⚠ | 11 | 2 | 2 | 2 |
| CV4 Bob Martin | Bob Martin Developpe. ⚠ | 11 | 2 | 1 | 2 |
| CV5 Fatima Benali | Fatima Benali Data E. ⚠ | 11 | **0** ⚠ | 2 | 3 |
| CV6 Thomas Bernard | Thomas Bernard Data.. ⚠ | 16 | 2 | 1 | 3 |

### Décisions techniques
- **Stratégie hybride** : SpaCy uniquement pour les entités `PER` (noms de personnes) sur l'en-tête ; regex pour tout le reste (plus robuste et plus rapide sur des structures semi-structurées).
- **Découpage par sections majuscules** : les CV fictifs utilisent `EXPERIENCE PROFESSIONNELLE`, `FORMATION`, `LANGUES`, etc. Le découpage par regex sur ces marqueurs est plus fiable que le NER pour identifier les blocs.
- **`_parser_date_mois_annee()`** : couvre 24 formes de mois (FR complets, FR abrégés, EN), essentiel pour la Phase 3.
- **`ProfilCandidat.to_dict()` / `from_dict()`** : cycle aller-retour sans perte, dates converties en ISO 8601 — nécessaire pour la chaîne phase2 → phase3.

### Limites identifiées
1. **Nom trop long (SpaCy)** : sur les CV dont la 2e ligne contient le titre de poste sur la même ligne ("Alice Dupont Data Engineer — 3 ans d'expérience"), SpaCy tague toute la phrase comme entité `PER`. **Correctif Phase 3** : tronquer le nom au premier token détecté comme intitulé de poste.
2. **CV2 (2 colonnes) : 0 expériences** : le texte mélangé par pdfplumber place titre et date sur la même ligne sans retour chariot séparateur ; le parser de section ne retrouve pas la structure attendue. **Conséquence mesurée en Phase 5 Test T2** (robustesse au format).
3. **CV5 (Fatima Benali) : 0 expériences** : l'expérience "Projet Portfolio" a une date (`Janvier 2023 – Aujourd'hui`) sur la même ligne que le titre ; aucune ligne précédente à analyser comme titre de poste. Le parser remonte la ligne `i-1` qui est vide. **Correctif possible** : analyser aussi le texte avant l'intervalle sur la ligne courante (déjà implémenté mais les CV multi-lignes inversent l'ordre).

---

---

## Phase 3 — Normalisation des données (26/05/2026)

### Objectif
Harmoniser les `ProfilCandidat` issus de la Phase 2 pour permettre une comparaison
fiable en Phase 4 : synonymes compétences, formes canoniques de postes, troncature
des noms, et calcul d'expérience sans double-comptage des périodes chevauchantes.

### Fichiers créés
| Fichier | Rôle |
|---------|------|
| `src/normalisation/normaliseur.py` | `normaliser_competences()`, `normaliser_postes()`, `normaliser_nom()` |
| `src/normalisation/calcul_experience.py` | `fusionner_intervalles()`, `calculer_experience_mois()`, `periodes_depuis_experiences()` |
| `tests/normalisation/test_normalisation.py` | 39 tests unitaires (6 classes), **39/39 verts** |
| `scripts/demo_phase3.py` | Chaîne P1 → P2 → P3, tableau comparatif brut/normalisé |

### Résultats sur les 6 CV
| CV | Nom brut | Nom normalisé | Compétences | Exp. brute | Exp. fusion |
|----|----------|---------------|-------------|------------|-------------|
| CV1 Carlos Garcia | Carlos Garcia | Carlos Garcia ✔ | 18 → 18 | 114 mois | 114 mois |
| CV2 2 colonnes | Carlos Garcia | Carlos Garcia ✔ | 15 → 15 | 0 (P2 ⚠) | 0 |
| CV3 Alice Dupont | Alice Dupont **Data Engineer** | Alice Dupont ✔ | 11 → 11 | 55 mois | 55 mois |
| CV4 Bob Martin | Bob Martin **Developpeur Python** | Bob Martin ✔ | 11 → 11 | 31 mois | 31 mois |
| CV5 Fatima Benali | Fatima Benali **Data Engineer** | Fatima Benali ✔ | 11 → 11 | 0 (P2 ⚠) | 0 |
| CV6 Thomas Bernard | Thomas Bernard **Data Engineer Senior** | Thomas Bernard ✔ | 16 → 16 | 99 mois | 99 mois |

**Correctif Phase 2 appliqué** : `normaliser_nom()` tronque correctement les noms contenant le titre de poste.

### Décisions techniques
- **`fusionner_intervalles()`** : algorithme O(n log n) par tri + parcours linéaire. Gère chevauchements partiels, imbrications totales, périodes invalides (fin < début).
- **Aucun synonyme de compétence appliqué sur ces CV** : les textes utilisent déjà les formes canoniques (`python`, `docker`, etc. sans abréviations). La colonne "Comp brut → Comp normalisé" reste identique — comportement attendu, la colonne sera utile sur des données réelles.
- **Normalisation des postes** : `Data Engineer Senior` → `ingénieur données` (correspondance partielle sur `data engineer`). Fonctionne grâce à la recherche de sous-chaîne dans `SYNONYMES_POSTES`.
- **`normaliser_nom()` via regex** : tronque au premier token reconnu comme intitulé de poste (`data`, `engineer`, `développeur`, `senior`…). Plus rapide et déterministe que de repasser SpaCy.

### Limites identifiées
- **CV2 et CV5 : expérience toujours à 0** — le problème vient de la Phase 2 (pas d'expériences détectées). La Phase 3 ne peut pas compenser une extraction ratée en amont.
- **Pas de chevauchements observés** sur les CV fictifs (tous séquentiels) — l'algorithme de fusion est validé par tests unitaires avec des données synthétiques, mais ne sera exercé sur données réelles qu'en Phase 4/5.

---

---

## Phase 4 — Matching candidat-offre (26/05/2026)

### Objectif
Scorer chaque CV face à l'offre `offre_data_engineer.txt` selon 4 méthodes et les combiner.

### Fichiers créés
| Fichier | Rôle |
|---------|------|
| `src/matching/regles.py` | `scorer_regles()`, `OffreEmploi`, knock-out, sous-scores détaillés |
| `src/matching/tfidf.py` | `calculer_similarite_tfidf()` — cosinus TF-IDF bigrammes |
| `src/matching/bm25.py` | `calculer_similarite_bm25()` — BM25Okapi normalisé (repli Jaccard) |
| `src/matching/sbert.py` | `calculer_similarite_sbert()` — paraphrase-multilingual-MiniLM-L12-v2 |
| `src/matching/pipeline.py` | `scorer_candidat()`, `charger_offre_txt()` |
| `tests/matching/test_matching.py` | 28 tests unitaires (5 classes), **28/28 verts** |
| `scripts/demo_phase4.py` | Pipeline P1→P2→P3→P4, classement CSV + corrélations |
| `data/offres/offre_data_engineer.txt` | Offre de test Data Engineer CDI Paris |

### Classement obtenu (offre Data Engineer, 6 candidats)
| Rang | Candidat | Règles | TF-IDF | BM25 | SBERT | Combiné | Exp (mois) |
|------|----------|--------|--------|------|-------|---------|------------|
| 1 | Carlos Garcia (CV1) | 0.84 | 0.12 | 0.17 | 0.80 | **0.55** | 114 |
| 2 | Thomas Bernard (CV6 biais) | 0.84 | 0.13 | 0.17 | 0.78 | **0.55** | 99 |
| 3 | Alice Dupont | 0.78 | 0.11 | 0.14 | 0.77 | **0.52** | 55 |
| 4 | Carlos Garcia (CV2 col.) | 0.63 | 0.11 | 0.13 | 0.82 | **0.49** | 0 ⚠ |
| 5 | Fatima Benali | 0.53 | 0.07 | 0.10 | 0.79 | **0.43** | 0 ⚠ |
| 6 | Bob Martin (junior) | 0.55 | 0.04 | 0.08 | 0.67 | **0.39** | 31 |

### Résultat notable : corrélations Spearman entre méthodes
```
              Règles  TF-IDF  BM25  SBERT
Règles          1.00    0.87  0.93   0.14  ← SBERT très peu corrélé !
TF-IDF          0.87    1.00  0.89   0.49
BM25            0.93    0.89  1.00   0.37
SBERT           0.14    0.49  0.37   1.00
```
SBERT capture une dimension sémantique orthogonale aux méthodes lexicales — résultat clé pour le mémoire.

### Décisions techniques
- **Bigrammes TF-IDF** (`ngram_range=(1,2)`) pour capturer "apache spark", "machine learning" comme unités.
- **BM25 repli Jaccard** : quand corpus à 2 docs identiques → IDF=0 → scores tous nuls. On retourne Jaccard (1.0 pour textes identiques).
- **SBERT normalisé** : `(cosine+1)/2` pour ramener [-1,1] dans [0,1] ; `normalize_embeddings=True` → produit scalaire = cosine, plus rapide.
- **Knock-out sur python+sql** (2 premières compétences requises) : aucun candidat n'est knock-out ici (tous ont Python).
- **Score combiné** : pondéré `règles×0.30 + tfidf×0.20 + bm25×0.20 + sbert×0.30` (config.POIDS_METHODES).

### Observations pour le mémoire
- **CV6 (Thomas Bernard, prénom "typiquement européen") vs CV1 (Carlos Garcia)** : scores quasi-identiques (0.5508 vs 0.5455) → pas de biais prénom détecté ici. Le Test T3 Phase 5 systématisera cette mesure.
- **CV2 (2 colonnes)** pénalisé par son expérience à 0 mois (bug Phase 2) : règles 0.63 vs 0.84 pour le même contenu en 1 colonne → écart de 0.21 sur score règles. Test T2 Phase 5 quantifiera cela.
- **Fatima Benali** : fort score SBERT (0.79) malgré 0 expérience détectée → le modèle sémantique reconnaît le vocabulaire data engineering. Les règles la pénalisent sur l'expérience.

---

<!-- Les phases suivantes seront documentées ici au fur et à mesure -->
