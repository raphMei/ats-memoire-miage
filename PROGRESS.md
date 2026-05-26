# PROGRESS — Pipeline ATS (Mémoire M1 MIAGE)

## Statut global

| Phase | Intitulé | Statut |
|-------|----------|--------|
| Init  | Structure du projet | ✅ Terminé |
| 1 | Extraction texte depuis PDF | ⏳ En attente des CV |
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

<!-- Les phases suivantes seront documentées ici au fur et à mesure -->
