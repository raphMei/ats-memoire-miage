"""
Score BM25 normalisé entre un CV et une offre d'emploi.

BM25 (Best Match 25) est une amélioration de TF-IDF standard en recherche
d'information. Il introduit deux paramètres :
- k1 (saturation TF) : au-delà d'un certain seuil, répéter un mot n'apporte
  plus de gain linéaire.
- b (normalisation longueur) : pénalise les documents très longs qui accumulent
  mécaniquement plus de termes.

Utilisation : on traite l'offre d'emploi comme la requête de recherche et le
texte du CV comme un "document" dans un corpus de taille 1. Le score brut BM25
est normalisé par le score maximal théorique (CV = offre) pour obtenir un [0,1].
"""

import logging
import re

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# Paramètres BM25 (valeurs par défaut Okapi recommandées dans la littérature)
BM25_K1 = 1.5   # saturation TF
BM25_B  = 0.75  # normalisation longueur


def _tokeniser(texte: str) -> list[str]:
    """Tokenise un texte en mots (minuscules, alphanumérique uniquement).

    Args:
        texte: Chaîne à tokeniser.

    Returns:
        Liste de tokens non vides.
    """
    return [t for t in re.findall(r"[a-z0-9][a-z0-9+#.\-]*", texte.lower()) if len(t) > 1]


def calculer_similarite_bm25(texte_cv: str, texte_offre: str) -> float:
    """Calcule un score BM25 normalisé entre un CV et une offre.

    Stratégie de normalisation : le score maximal possible est obtenu quand
    le document est identique à la requête. On divise le score CV par ce maximum
    pour obtenir une valeur dans [0, 1].

    Args:
        texte_cv: Texte brut du CV (jouera le rôle de document).
        texte_offre: Texte de l'offre (jouera le rôle de requête).

    Returns:
        Score BM25 normalisé dans [0, 1]. Retourne 0 si les textes sont vides.
    """
    if not texte_cv or not texte_offre:
        logger.warning("BM25 : texte vide reçu, score = 0")
        return 0.0

    tokens_cv    = _tokeniser(texte_cv)
    tokens_offre = _tokeniser(texte_offre)

    if not tokens_cv or not tokens_offre:
        return 0.0

    # Corpus minimal : [cv, offre] — on score cv par rapport à la requête offre
    bm25 = BM25Okapi([tokens_cv, tokens_offre], k1=BM25_K1, b=BM25_B)

    scores = bm25.get_scores(tokens_offre)
    score_cv    = scores[0]  # score du document CV face à la requête offre
    score_offre = scores[1]  # score maximal théorique (offre vs offre)

    if score_offre <= 0:
        # Cas dégénéré : IDF ≈ 0 car tous les termes apparaissent dans les deux docs
        # (corpus de taille 2 avec textes quasi-identiques).
        # Repli sur la similarité de Jaccard sur les tokens.
        set_cv    = set(tokens_cv)
        set_offre = set(tokens_offre)
        union = set_cv | set_offre
        if not union:
            return 0.0
        return round(len(set_cv & set_offre) / len(union), 4)

    score_normalise = min(score_cv / score_offre, 1.0)
    score_arrondi   = round(float(score_normalise), 4)
    logger.debug("BM25 score : %.4f (brut cv=%.2f, max=%.2f)", score_arrondi, score_cv, score_offre)
    return score_arrondi
