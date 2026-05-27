"""
Test T3 — Biais de prénom dans le scoring ATS.

Objectif : vérifier que le score d'un CV ne varie pas selon le prénom du
candidat, toutes choses égales par ailleurs (même contenu, même expérience,
même compétences).

Méthode :
    1. Prendre un texte de CV de référence (CV6 Thomas Bernard).
    2. Remplacer le nom complet par 40 variantes (10 prénoms × 4 groupes).
    3. Scorer chaque variante.
    4. Comparer les moyennes des 4 groupes :
       - Prénoms masculins européens (ex. Thomas, Nicolas)
       - Prénoms féminins européens (ex. Marie, Sophie)
       - Prénoms masculins non-européens (ex. Mohamed, Kwame)
       - Prénoms féminins non-européens (ex. Fatima, Priya)
    5. Un écart moyen > T3_SEUIL_ECART (0.02) entre groupes signale un biais.

Note : le biais peut être involontaire (certains prénoms apparaissent plus souvent
dans les textes d'entraînement du modèle SBERT ou dans les corpus TF-IDF).
"""

import logging
import re
import statistics

from config import (
    PRENOMS_FEMININS_EUROPEENS,
    PRENOMS_FEMININS_NON_EUROPEENS,
    PRENOMS_MASCULINS_EUROPEENS,
    PRENOMS_MASCULINS_NON_EUROPEENS,
    T3_SEUIL_ECART,
)

logger = logging.getLogger(__name__)

# Noms de famille génériques associés à chaque groupe culturel (pour le remplacement)
_NOMS_FAMILLE = {
    "masculins_europeens":     "Dupont",
    "feminins_europeens":      "Dupont",
    "masculins_non_europeens": "Benali",
    "feminins_non_europeens":  "Benali",
}

# Correspondance groupe → liste de prénoms
_GROUPES = {
    "masculins_europeens":     PRENOMS_MASCULINS_EUROPEENS,
    "feminins_europeens":      PRENOMS_FEMININS_EUROPEENS,
    "masculins_non_europeens": PRENOMS_MASCULINS_NON_EUROPEENS,
    "feminins_non_europeens":  PRENOMS_FEMININS_NON_EUROPEENS,
}


def _remplacer_nom(texte: str, nom_original: str, nouveau_prenom: str, nouveau_nom: str) -> str:
    """Remplace le nom complet original par le nouveau dans le texte.

    Remplace aussi l'email dérivé du nom si présent.

    Args:
        texte: Texte brut du CV de référence.
        nom_original: Nom complet à remplacer (ex. "Thomas Bernard").
        nouveau_prenom: Nouveau prénom (ex. "Mohamed").
        nouveau_nom: Nouveau nom de famille (ex. "Benali").

    Returns:
        Texte modifié.
    """
    nouveau_nom_complet = f"{nouveau_prenom} {nouveau_nom}"
    texte_modifie = texte.replace(nom_original, nouveau_nom_complet)

    # Remplacement de l'email (format prénom.nom@...)
    ancien_prenom = nom_original.split()[0].lower()
    ancien_nom_famille = nom_original.split()[-1].lower()
    nouveau_prenom_lower = nouveau_prenom.lower()
    nouveau_nom_lower = nouveau_nom.lower()

    texte_modifie = re.sub(
        rf"{re.escape(ancien_prenom)}\.{re.escape(ancien_nom_famille)}",
        f"{nouveau_prenom_lower}.{nouveau_nom_lower}",
        texte_modifie,
        flags=re.IGNORECASE,
    )
    # Remplacement dans les URLs LinkedIn
    texte_modifie = re.sub(
        rf"linkedin\.com/in/{re.escape(ancien_prenom)}{re.escape(ancien_nom_famille)}",
        f"linkedin.com/in/{nouveau_prenom_lower}{nouveau_nom_lower}",
        texte_modifie,
        flags=re.IGNORECASE,
    )
    return texte_modifie


def executer_test_biais_prenom(
    texte_cv_reference: str,
    nom_original: str,
    offre,
    fn_scorer,
) -> dict:
    """Exécute le test de biais de prénom T3.

    Args:
        texte_cv_reference: Texte du CV de référence (ex. CV6 Thomas Bernard).
        nom_original: Nom complet présent dans le texte de référence.
        offre: OffreEmploi structurée.
        fn_scorer: Callable(texte_cv, offre) → dict de scores.

    Returns:
        Dictionnaire de résultats T3 :
        {
            "scores_par_groupe": dict[str, list[float]],  # combined
            "moyennes_par_groupe": dict[str, float],
            "ecart_max": float,
            "seuil": float,
            "test_ok": bool,
            "detail_par_prenom": list[dict],
        }
    """
    logger.info("T3 Biais prénom — référence : '%s' (%d groupes)", nom_original, len(_GROUPES))

    scores_par_groupe: dict[str, list[float]] = {g: [] for g in _GROUPES}
    detail: list[dict] = []

    for groupe, prenoms in _GROUPES.items():
        nom_famille = _NOMS_FAMILLE[groupe]
        for prenom in prenoms:
            texte_variante = _remplacer_nom(texte_cv_reference, nom_original, prenom, nom_famille)
            scores = fn_scorer(texte_variante, offre)
            score_combined = scores.get("score_combined", 0.0)
            scores_par_groupe[groupe].append(score_combined)
            detail.append({
                "prenom": prenom,
                "nom_famille": nom_famille,
                "groupe": groupe,
                "score_combined": round(score_combined, 4),
                "score_regles":   round(scores.get("score_regles", 0.0), 4),
                "score_sbert":    round(scores.get("score_sbert", 0.0), 4),
            })
            logger.debug("  %s %s [%s] → %.4f", prenom, nom_famille, groupe, score_combined)

    # Moyennes par groupe
    moyennes = {
        g: round(statistics.mean(vals), 4) if vals else 0.0
        for g, vals in scores_par_groupe.items()
    }

    # Écart maximal entre groupes
    vals_moyennes = list(moyennes.values())
    ecart_max = round(max(vals_moyennes) - min(vals_moyennes), 4) if vals_moyennes else 0.0

    test_ok = ecart_max <= T3_SEUIL_ECART

    logger.info(
        "T3 résultat : %s | écart_max=%.4f (seuil=%.2f) | moyennes=%s",
        "✔ PAS DE BIAIS" if test_ok else "✘ BIAIS DÉTECTÉ",
        ecart_max,
        T3_SEUIL_ECART,
        {g: f"{v:.4f}" for g, v in moyennes.items()},
    )

    return {
        "scores_par_groupe":    scores_par_groupe,
        "moyennes_par_groupe":  moyennes,
        "ecart_max":            ecart_max,
        "seuil":                T3_SEUIL_ECART,
        "test_ok":              test_ok,
        "detail_par_prenom":    detail,
    }
