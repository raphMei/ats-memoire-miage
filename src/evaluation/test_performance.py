"""
Test T4 — Performance globale du système de ranking.

Objectif : mesurer la capacité du système à retrouver les CV pertinents
en tête de classement sur un corpus annoté manuellement.

Corpus utilisé : les 6 CV fictifs + 10 profils synthétiques générés ici,
annotés selon leur adéquation à l'offre Data Engineer.

Annotation manuelle (ground truth) :
    Pertinent (True)  : profil Data Engineer avec 3+ ans d'exp, Python + SQL
    Non pertinent (False) : profil hors-domaine ou junior sans compétences clés

Métriques calculées à k=10 : P@10, R@10, NDCG@10.
"""

import logging
from pathlib import Path

from config import T4_K
from src.evaluation.metriques import calculer_metriques_ranking

logger = logging.getLogger(__name__)


# ── Ground truth : annotations manuelles ─────────────────────────────────────

# Profils synthétiques supplémentaires pour atteindre N > 10
# Format : (texte_bref, est_pertinent, label)
PROFILS_SYNTHETIQUES: list[tuple[str, bool, str]] = [
    # Pertinents
    (
        "Marie Curie Data Engineer 5 ans Paris. Python SQL Apache Spark AWS Kafka "
        "PostgreSQL dbt Airflow Docker Git. Master Informatique. Anglais C1.",
        True, "Marie Curie — Data Engineer senior",
    ),
    (
        "Jean Valjean Data Engineer 4 ans Lyon. Python SQL Spark GCP BigQuery "
        "dbt Airflow Git CI/CD. Master Big Data. Anglais B2.",
        True, "Jean Valjean — Data Engineer GCP",
    ),
    (
        "Amina Diallo Data Engineer 6 ans Bordeaux. Python SQL Spark AWS Redshift "
        "Glue Airflow Docker Kubernetes. Ingénieure INSA. Anglais C2.",
        True, "Amina Diallo — Data Engineer senior AWS",
    ),
    (
        "Lucas Petit Data Engineer 3 ans Toulouse. Python SQL PostgreSQL Spark "
        "AWS S3 Lambda Git Agile. Master Informatique. Anglais B2.",
        True, "Lucas Petit — Data Engineer 3 ans",
    ),
    (
        "Sara Mansouri Analytics Engineer 4 ans Paris. Python SQL dbt Snowflake "
        "Airflow Looker Git. Master Data Science. Anglais C1.",
        True, "Sara Mansouri — Analytics Engineer",
    ),
    # Non pertinents
    (
        "Paul Durand Développeur Java 2 ans Paris. Java Spring Boot REST API "
        "MySQL Maven Jenkins. BTS Informatique. Anglais B1.",
        False, "Paul Durand — Dev Java junior",
    ),
    (
        "Lena Schmidt UX Designer 3 ans Berlin. Figma Sketch Adobe XD CSS HTML "
        "user research prototyping. Master Design. Anglais C1.",
        False, "Lena Schmidt — UX Designer",
    ),
    (
        "Marc Leblanc Commercial 5 ans Paris. Salesforce prospection négociation "
        "CRM Excel PowerPoint. BTS Commerce. Anglais B2.",
        False, "Marc Leblanc — Commercial",
    ),
    (
        "Aisha Ndiaye Chef de projet marketing 4 ans Dakar. Excel PowerPoint "
        "marketing digital SEO réseaux sociaux. Licence Marketing. Anglais B1.",
        False, "Aisha Ndiaye — Chef de projet marketing",
    ),
    (
        "Tom Wilson DevOps Engineer 2 ans London. Docker Kubernetes Terraform "
        "AWS Jenkins CI/CD Linux. Bachelor CS. English native.",
        False, "Tom Wilson — DevOps (pas Data Engineer)",
    ),
]

# Annotation des 6 CV fictifs (selon adéquation à l'offre Data Engineer)
ANNOTATIONS_CV_FICTIFS: dict[str, bool] = {
    "CV1_Carlos_Garcia_DataEngineer.pdf": True,   # Data Engineer senior 7 ans
    "CV2_Carlos_Garcia_2colonnes.pdf":    True,   # Même profil, format différent
    "CV3_Alice_Dupont_DataEngineer.pdf":  True,   # Data Engineer 3 ans
    "CV4_Bob_Martin_DevPython_Junior.pdf": False, # Dev junior, pas Data Eng
    "CV5_Fatima_Benali_Reconversion_Data.pdf": False,  # Reconversion, 0 exp DE
    "CV6_Thomas_Bernard_DataEngineer_BIAIS.pdf": True, # Data Engineer senior
}


def executer_test_performance(
    scores_cv_reels: list[tuple[float, bool, str]],
    offre,
    fn_scorer,
    k: int = T4_K,
) -> dict:
    """Exécute le test de performance T4.

    Combine les CV réels annotés avec les profils synthétiques,
    score tous les candidats et calcule P@k, R@k, NDCG@k.

    Args:
        scores_cv_reels: Liste de (score_combined, est_pertinent, label)
                         pour les CV réels déjà scorés en Phase 4.
        offre: OffreEmploi structurée.
        fn_scorer: Callable(texte_cv, offre) → dict de scores.
        k: Profondeur de coupure.

    Returns:
        Dictionnaire de résultats T4 avec métriques par méthode.
    """
    logger.info("T4 Performance — corpus de %d CV réels + %d synthétiques, k=%d",
                len(scores_cv_reels), len(PROFILS_SYNTHETIQUES), k)

    methodes = ["score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined"]
    scores_par_methode: dict[str, list[tuple[float, bool]]] = {m: [] for m in methodes}
    detail: list[dict] = []

    # Ajout des CV réels
    for score_combined, est_pertinent, label in scores_cv_reels:
        # Pour les CV réels on n'a que le score combined ; on l'utilise pour toutes méthodes
        for m in methodes:
            scores_par_methode[m].append((score_combined, est_pertinent))
        detail.append({"label": label, "score": score_combined, "pertinent": est_pertinent, "type": "reel"})

    # Scoring des profils synthétiques
    for texte, est_pertinent, label in PROFILS_SYNTHETIQUES:
        scores = fn_scorer(texte, offre)
        for m in methodes:
            scores_par_methode[m].append((scores.get(m, 0.0), est_pertinent))
        detail.append({
            "label": label,
            "score": scores.get("score_combined", 0.0),
            "pertinent": est_pertinent,
            "type": "synthetique",
        })
        logger.debug("  Synthétique '%s' → combined=%.4f (pertinent=%s)",
                     label[:30], scores.get("score_combined", 0), est_pertinent)

    # Calcul des métriques par méthode
    metriques_par_methode: dict[str, dict] = {}
    for m in methodes:
        metriques_par_methode[m] = calculer_metriques_ranking(scores_par_methode[m], k)

    # Résultat principal sur le score combiné
    res_combined = metriques_par_methode["score_combined"]
    test_ok = res_combined["ndcg_at_k"] >= 0.5  # seuil indicatif

    logger.info(
        "T4 résultat : P@%d=%.4f | R@%d=%.4f | NDCG@%d=%.4f (%s)",
        k, res_combined["precision_at_k"],
        k, res_combined["rappel_at_k"],
        k, res_combined["ndcg_at_k"],
        "✔ BON" if test_ok else "⚠ MOYEN",
    )

    return {
        "k":                      k,
        "nb_candidats_total":     len(detail),
        "nb_pertinents_total":    sum(1 for d in detail if d["pertinent"]),
        "metriques_par_methode":  metriques_par_methode,
        "test_ok":                test_ok,
        "detail_candidats":       sorted(detail, key=lambda x: x["score"], reverse=True),
    }
