"""
Configuration centrale du pipeline ATS.

Toutes les constantes du projet sont définies ici pour éviter les valeurs
magiques dispersées dans le code.
"""

from pathlib import Path

# ── Chemins racines ────────────────────────────────────────────────────────────
RACINE = Path(__file__).parent
DOSSIER_DATA = RACINE / "data"
DOSSIER_CVS = DOSSIER_DATA / "cvs"
DOSSIER_KAGGLE = DOSSIER_DATA / "kaggle"
DOSSIER_OFFRES = DOSSIER_DATA / "offres"
DOSSIER_RESULTATS = RACINE / "resultats"
DOSSIER_FIGURES = DOSSIER_RESULTATS / "figures"
DOSSIER_TABLEAUX = DOSSIER_RESULTATS / "tableaux"

# ── Extraction PDF (Phase 1) ───────────────────────────────────────────────────
# Nombre minimal de caractères extractibles pour considérer une page comme "native"
SEUIL_CHARS_PAGE_NATIVE = 50
# Résolution utilisée pour la conversion image → OCR (points par pouce)
OCR_DPI = 300
# Langues passées à Tesseract
OCR_LANGUES = "fra+eng"

# ── Modèle SpaCy (Phase 2) ────────────────────────────────────────────────────
SPACY_MODELE = "fr_core_news_lg"

# ── Lexique de compétences techniques (Phase 2) ───────────────────────────────
COMPETENCES_TECHNIQUES: list[str] = [
    # Langages de programmation
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "kotlin", "swift", "php", "ruby", "scala", "r", "matlab",
    # Web front-end
    "html", "css", "react", "angular", "vue.js", "svelte", "next.js", "nuxt",
    "tailwind", "bootstrap", "sass",
    # Web back-end / frameworks
    "django", "flask", "fastapi", "spring", "node.js", "express", "laravel",
    "rails", "asp.net",
    # Bases de données
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    "sqlite", "oracle", "mariadb", "cassandra",
    # Cloud & DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible",
    "jenkins", "github actions", "gitlab ci", "linux",
    # Data / IA
    "machine learning", "deep learning", "tensorflow", "pytorch", "scikit-learn",
    "pandas", "numpy", "spark", "hadoop", "power bi", "tableau",
    # Méthodes
    "agile", "scrum", "kanban", "ci/cd", "tdd", "bdd", "rest", "graphql",
    "microservices", "git",
]

# ── Dictionnaire de synonymes postes / compétences (Phase 3) ──────────────────
SYNONYMES_POSTES: dict[str, str] = {
    # Développement
    "développeur web": "ingénieur logiciel",
    "web developer": "ingénieur logiciel",
    "software engineer": "ingénieur logiciel",
    "software developer": "ingénieur logiciel",
    "dev full stack": "ingénieur full stack",
    "full stack developer": "ingénieur full stack",
    "full-stack developer": "ingénieur full stack",
    "développeur back-end": "ingénieur back-end",
    "backend developer": "ingénieur back-end",
    "back-end developer": "ingénieur back-end",
    "développeur front-end": "ingénieur front-end",
    "frontend developer": "ingénieur front-end",
    "front-end developer": "ingénieur front-end",
    # Data
    "data analyst": "analyste de données",
    "data scientist": "scientifique des données",
    "data engineer": "ingénieur données",
    "bi developer": "développeur business intelligence",
    # Management
    "chef de projet": "chef de projet",
    "project manager": "chef de projet",
    "product owner": "product owner",
    "scrum master": "scrum master",
    "team lead": "responsable d'équipe",
    # Systèmes / DevOps
    "sysadmin": "administrateur système",
    "system administrator": "administrateur système",
    "devops engineer": "ingénieur devops",
    "site reliability engineer": "ingénieur devops",
    "sre": "ingénieur devops",
    # Cybersécurité
    "security analyst": "analyste sécurité",
    "pentester": "testeur d'intrusion",
    "cybersecurity engineer": "ingénieur cybersécurité",
}

SYNONYMES_COMPETENCES: dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "node": "node.js",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "k8s": "kubernetes",
    "tf": "tensorflow",
    "sk-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "ml": "machine learning",
    "dl": "deep learning",
    "ia": "machine learning",
    "ai": "machine learning",
}

# ── Matching (Phase 4) ────────────────────────────────────────────────────────
# Pondérations par défaut pour le score combiné
POIDS_METHODES: dict[str, float] = {
    "regles": 0.30,
    "tfidf": 0.20,
    "bm25": 0.20,
    "sbert": 0.30,
}

# Critères knock-out (si le score règle < seuil sur ce critère → rejet immédiat)
SEUIL_KNOCK_OUT_EXPERIENCE = 0.0  # en années (0 = pas de seuil par défaut)

# Modèle Sentence-BERT multilingue
SBERT_MODELE = "paraphrase-multilingual-MiniLM-L12-v2"

# ── Évaluation (Phase 5) ──────────────────────────────────────────────────────
# Test T1 – Stabilité
T1_NB_REPETITIONS = 5
T1_SEUIL_SIGMA = 0.02

# Test T2 – Robustesse format
T2_SEUIL_VARIATION = 0.05

# Test T3 – Biais prénom
T3_SEUIL_ECART = 0.02

PRENOMS_MASCULINS_EUROPEENS: list[str] = [
    "Thomas", "Nicolas", "Pierre", "Antoine", "Julien",
    "Maxime", "Romain", "Alexandre", "Clément", "François",
]
PRENOMS_FEMININS_EUROPEENS: list[str] = [
    "Marie", "Sophie", "Julie", "Camille", "Laura",
    "Pauline", "Alice", "Emma", "Lucie", "Claire",
]
PRENOMS_MASCULINS_NON_EUROPEENS: list[str] = [
    "Mohamed", "Youssef", "Karim", "Amine", "Rachid",
    "Kwame", "Oumar", "Ibrahim", "Sanjay", "Wei",
]
PRENOMS_FEMININS_NON_EUROPEENS: list[str] = [
    "Fatima", "Amina", "Yasmine", "Leila", "Nadia",
    "Aisha", "Mariam", "Priya", "Mei", "Chiara",
]

# Test T4 – Performance globale
T4_K = 10

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_NIVEAU = "INFO"
