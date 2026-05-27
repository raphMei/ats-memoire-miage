"""
Métriques d'évaluation de la performance de ranking (Test T4).

Implémentation de :
- Précision@k (P@k) : proportion de vrais pertinents dans les k premiers résultats.
- Rappel@k (R@k)    : proportion des pertinents réels retrouvés dans les k premiers.
- NDCG@k            : Normalized Discounted Cumulative Gain — récompense les vrais
                       pertinents placés en tête de classement.

Référence : Järvelin & Kekäläinen (2002), IR Journal.
"""

import logging
import math

logger = logging.getLogger(__name__)


def precision_at_k(classement: list[bool], k: int) -> float:
    """Calcule la précision@k.

    Args:
        classement: Liste ordonnée de booléens (True = pertinent, False = non pertinent).
                    Le premier élément est le mieux classé.
        k: Nombre de résultats à considérer.

    Returns:
        P@k dans [0, 1].
    """
    if k <= 0:
        return 0.0
    top_k = classement[:k]
    return round(sum(top_k) / k, 4)


def rappel_at_k(classement: list[bool], k: int, nb_pertinents_total: int) -> float:
    """Calcule le rappel@k.

    Args:
        classement: Liste ordonnée de booléens.
        k: Nombre de résultats à considérer.
        nb_pertinents_total: Nombre total de documents pertinents dans le corpus.

    Returns:
        R@k dans [0, 1]. Retourne 0 si nb_pertinents_total == 0.
    """
    if nb_pertinents_total <= 0 or k <= 0:
        return 0.0
    top_k = classement[:k]
    return round(sum(top_k) / nb_pertinents_total, 4)


def dcg_at_k(classement: list[bool], k: int) -> float:
    """Calcule le DCG@k (Discounted Cumulative Gain).

    DCG = Σ (rel_i / log2(i+1)) pour i de 1 à k.
    Pour un classement binaire (pertinent=1, non pertinent=0).

    Args:
        classement: Liste ordonnée de booléens.
        k: Nombre de résultats à considérer.

    Returns:
        Valeur DCG (non normalisée).
    """
    dcg = 0.0
    for i, pertinent in enumerate(classement[:k], start=1):
        if pertinent:
            dcg += 1.0 / math.log2(i + 1)
    return dcg


def ndcg_at_k(classement: list[bool], k: int) -> float:
    """Calcule le NDCG@k (Normalized DCG).

    NDCG@k = DCG@k / IDCG@k, où IDCG est le DCG du classement idéal
    (tous les pertinents en tête).

    Args:
        classement: Liste ordonnée de booléens.
        k: Nombre de résultats à considérer.

    Returns:
        NDCG@k dans [0, 1]. Retourne 1.0 si aucun pertinent (cas dégénéré).
    """
    nb_pertinents = sum(classement)
    if nb_pertinents == 0:
        return 1.0  # aucun pertinent dans le corpus : classement parfait par convention

    # Classement idéal : tous les pertinents d'abord
    ideal = [True] * nb_pertinents + [False] * (len(classement) - nb_pertinents)
    idcg = dcg_at_k(ideal, k)

    if idcg == 0:
        return 0.0

    return round(dcg_at_k(classement, k) / idcg, 4)


def calculer_metriques_ranking(
    scores_annotes: list[tuple[float, bool]],
    k: int,
) -> dict:
    """Calcule P@k, R@k et NDCG@k depuis une liste de (score, pertinent).

    Args:
        scores_annotes: Liste de tuples (score, est_pertinent). L'ordre n'importe
                        pas, le tri par score décroissant est effectué ici.
        k: Profondeur de coupure.

    Returns:
        Dictionnaire {"precision_at_k": float, "rappel_at_k": float, "ndcg_at_k": float,
                      "k": int, "nb_pertinents_total": int, "classement": list[bool]}.
    """
    # Tri par score décroissant
    tries = sorted(scores_annotes, key=lambda x: x[0], reverse=True)
    classement = [pertinent for _, pertinent in tries]
    nb_pertinents_total = sum(classement)

    p_k   = precision_at_k(classement, k)
    r_k   = rappel_at_k(classement, k, nb_pertinents_total)
    ndcg  = ndcg_at_k(classement, k)

    logger.info(
        "Métriques @%d : P=%.4f | R=%.4f | NDCG=%.4f (%d pertinents / %d candidats)",
        k, p_k, r_k, ndcg, nb_pertinents_total, len(classement),
    )

    return {
        "precision_at_k":       p_k,
        "rappel_at_k":          r_k,
        "ndcg_at_k":            ndcg,
        "k":                    k,
        "nb_pertinents_total":  nb_pertinents_total,
        "classement":           classement,
    }
