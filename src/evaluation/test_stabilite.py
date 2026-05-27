"""
Test T1 — Stabilité du pipeline de scoring.

Objectif : vérifier qu'un même CV soumis N fois au pipeline produit toujours
le même score (ou des scores dont l'écart-type est < SEUIL).

Notre pipeline est déterministe (pas de dropout, pas d'aléatoire) donc on
attend sigma ≈ 0 pour toutes les méthodes. Ce test valide cette propriété
et constitue une baseline de référence pour le mémoire.

Pour les ATS commerciaux (boîtes noires), ce test révélerait des instabilités
liées aux sessions, à la charge serveur, ou à des processus de ML non déterministes.
"""

import logging
import statistics
from pathlib import Path
from typing import Optional

from config import T1_NB_REPETITIONS, T1_SEUIL_SIGMA

logger = logging.getLogger(__name__)


def executer_test_stabilite(
    texte_cv: str,
    offre,
    fn_scorer,
    nb_repetitions: int = T1_NB_REPETITIONS,
    source_fichier: str = "",
) -> dict:
    """Exécute le test de stabilité T1 sur un CV.

    Soumet le même texte CV `nb_repetitions` fois au pipeline de scoring
    et mesure l'écart-type de chaque méthode.

    Args:
        texte_cv: Texte brut du CV (déjà extrait en Phase 1).
        offre: OffreEmploi structurée.
        fn_scorer: Callable(texte_cv, offre) → dict de scores.
                   Doit retourner les clés score_regles, score_tfidf,
                   score_bm25, score_sbert, score_combined.
        nb_repetitions: Nombre de soumissions du même CV.
        source_fichier: Nom du fichier pour le rapport.

    Returns:
        Dictionnaire de résultats T1 :
        {
            "source_fichier": str,
            "nb_repetitions": int,
            "scores_par_methode": dict[str, list[float]],
            "moyennes": dict[str, float],
            "ecarts_types": dict[str, float],
            "max_variations": dict[str, float],
            "seuil_sigma": float,
            "methodes_ok": dict[str, bool],
            "test_ok": bool,
        }
    """
    logger.info("T1 Stabilité — %s (%d répétitions)", source_fichier or "cv", nb_repetitions)

    methodes = ["score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined"]
    historique: dict[str, list[float]] = {m: [] for m in methodes}

    for i in range(nb_repetitions):
        scores = fn_scorer(texte_cv, offre)
        for m in methodes:
            historique[m].append(scores.get(m, 0.0))
        logger.debug("  Répétition %d/%d — combined=%.4f", i + 1, nb_repetitions, scores.get("score_combined", 0))

    # Calcul des statistiques
    moyennes: dict[str, float] = {}
    ecarts_types: dict[str, float] = {}
    max_variations: dict[str, float] = {}

    for m, vals in historique.items():
        moyennes[m] = round(statistics.mean(vals), 6)
        ecarts_types[m] = round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 6)
        max_variations[m] = round(max(vals) - min(vals), 6)

    methodes_ok = {m: ecarts_types[m] < T1_SEUIL_SIGMA for m in methodes}
    test_ok = all(methodes_ok.values())

    logger.info(
        "T1 résultat : %s | sigma_max=%.6f (seuil=%.2f)",
        "✔ STABLE" if test_ok else "✘ INSTABLE",
        max(ecarts_types.values()),
        T1_SEUIL_SIGMA,
    )

    return {
        "source_fichier": source_fichier,
        "nb_repetitions": nb_repetitions,
        "scores_par_methode": historique,
        "moyennes": moyennes,
        "ecarts_types": ecarts_types,
        "max_variations": max_variations,
        "seuil_sigma": T1_SEUIL_SIGMA,
        "methodes_ok": methodes_ok,
        "test_ok": test_ok,
    }
