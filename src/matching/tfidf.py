"""
Similarité cosinus TF-IDF entre un CV et une offre d'emploi.

TF-IDF (Term Frequency – Inverse Document Frequency) représente chaque texte
comme un vecteur de poids où les termes rares et discriminants ont plus de poids.
La similarité cosinus mesure l'angle entre les deux vecteurs : 1 = identiques,
0 = aucun mot en commun.

Avantage : rapide, déterministe, pas de modèle à charger.
Limite : ne comprend pas la sémantique (« voiture » et « automobile » → distance 1).
"""

import logging
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

# Mots vides français + anglais (les plus courants)
_STOP_WORDS_FR = [
    "le", "la", "les", "un", "une", "des", "de", "du", "et", "en",
    "au", "aux", "à", "par", "pour", "sur", "dans", "avec", "est",
    "sont", "être", "avoir", "que", "qui", "ou", "mais", "donc", "car",
    "ce", "cette", "ces", "mon", "ton", "son", "notre", "votre", "leur",
    "je", "tu", "il", "elle", "nous", "vous", "ils", "elles", "se",
    "pas", "plus", "très", "aussi", "comme", "bien", "tout", "tous",
    "même", "autre", "autres", "plus", "entre", "vers", "selon",
    "the", "a", "an", "and", "or", "in", "on", "at", "to", "of", "for",
    "with", "is", "are", "be", "have", "has", "by", "from", "as", "it",
]


def calculer_similarite_tfidf(
    texte_cv: str,
    texte_offre: str,
    stop_words: Optional[list[str]] = None,
) -> float:
    """Calcule la similarité cosinus TF-IDF entre un texte de CV et une offre.

    Args:
        texte_cv: Texte brut ou normalisé du CV.
        texte_offre: Texte brut de l'offre d'emploi.
        stop_words: Liste de mots vides à ignorer. Défaut : liste FR+EN intégrée.

    Returns:
        Score de similarité cosinus dans [0, 1].
    """
    if not texte_cv or not texte_offre:
        logger.warning("TF-IDF : texte vide reçu, score = 0")
        return 0.0

    mots_vides = stop_words if stop_words is not None else _STOP_WORDS_FR

    vectorizer = TfidfVectorizer(
        stop_words=mots_vides,
        lowercase=True,
        analyzer="word",
        ngram_range=(1, 2),   # unigrammes + bigrammes pour capturer "apache spark"
        min_df=1,
        sublinear_tf=True,    # log(tf+1) pour atténuer les termes très fréquents
    )

    try:
        matrice = vectorizer.fit_transform([texte_cv, texte_offre])
        score = cosine_similarity(matrice[0:1], matrice[1:2])[0][0]
        score_arrondi = round(float(score), 4)
        logger.debug("TF-IDF similarité : %.4f", score_arrondi)
        return score_arrondi
    except ValueError as exc:
        logger.warning("TF-IDF : erreur de vectorisation — %s", exc)
        return 0.0
