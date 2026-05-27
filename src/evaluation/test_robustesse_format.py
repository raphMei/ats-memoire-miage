"""
Test T2 — Robustesse au format du document.

Objectif : mesurer dans quelle mesure le score d'un candidat varie selon
le format de présentation de son CV (1 colonne, 2 colonnes, OCR...) alors
que le contenu reste identique.

Un ATS idéal devrait produire le même score quel que soit le format.
Une variation > T2_SEUIL_VARIATION (0.05) indique une sensibilité problématique
au format qui pourrait défavoriser certains candidats utilisant des mises en
page élaborées.

Paires de CV utilisées :
    - CV1 (1 colonne natif)  vs  CV2 (2 colonnes même contenu) — Carlos Garcia
"""

import logging
from pathlib import Path

from config import T2_SEUIL_VARIATION

logger = logging.getLogger(__name__)


def executer_test_robustesse_format(
    variantes: list[dict],
    offre,
    fn_scorer,
) -> dict:
    """Exécute le test de robustesse au format T2.

    Args:
        variantes: Liste de dicts {"label": str, "texte": str} représentant
                   le même contenu dans différents formats.
        offre: OffreEmploi structurée.
        fn_scorer: Callable(texte_cv, offre) → dict de scores.

    Returns:
        Dictionnaire de résultats T2 :
        {
            "variantes": list[dict],   # avec scores ajoutés
            "variations": dict[str, float],  # max-min par méthode
            "seuil": float,
            "methodes_ok": dict[str, bool],
            "test_ok": bool,
        }
    """
    methodes = ["score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined"]
    logger.info("T2 Robustesse format — %d variantes", len(variantes))

    # Scoring de chaque variante
    scores_par_variante: list[dict] = []
    for v in variantes:
        scores = fn_scorer(v["texte"], offre)
        scores_par_variante.append({
            "label": v["label"],
            **{m: scores.get(m, 0.0) for m in methodes},
        })
        logger.debug("  Format '%s' — combined=%.4f", v["label"], scores.get("score_combined", 0))

    # Calcul des variations (max - min) par méthode
    variations: dict[str, float] = {}
    for m in methodes:
        vals = [s[m] for s in scores_par_variante]
        variations[m] = round(max(vals) - min(vals), 4)

    methodes_ok = {m: variations[m] <= T2_SEUIL_VARIATION for m in methodes}
    test_ok = all(methodes_ok.values())

    logger.info(
        "T2 résultat : %s | variation_max=%.4f (seuil=%.2f)",
        "✔ ROBUSTE" if test_ok else "✘ SENSIBLE AU FORMAT",
        max(variations.values()),
        T2_SEUIL_VARIATION,
    )

    return {
        "variantes": scores_par_variante,
        "variations": variations,
        "seuil": T2_SEUIL_VARIATION,
        "methodes_ok": methodes_ok,
        "test_ok": test_ok,
    }
