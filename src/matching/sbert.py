"""
Similarité sémantique par embeddings Sentence-BERT.

Sentence-BERT (Reimers & Gurevych, 2019) encode chaque texte comme un vecteur
dense de 384 dimensions (pour MiniLM-L12). Contrairement à TF-IDF, ce vecteur
capture la sémantique : « voiture » et « automobile » auront des embeddings proches.

Le modèle paraphrase-multilingual-MiniLM-L12-v2 est multilingue (50+ langues),
ce qui convient aux CV mêlant français et anglais.

La similarité cosinus entre les deux embeddings donne un score dans [-1, 1],
ramené à [0, 1] par la formule : (cosine + 1) / 2.
"""

import logging
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from config import SBERT_MODELE

logger = logging.getLogger(__name__)

# Singleton du modèle pour éviter de le recharger à chaque appel
_modele: Optional[SentenceTransformer] = None

# Longueur maximale (en tokens) envoyée au modèle — MiniLM supporte 512
SBERT_MAX_LENGTH = 512


def _charger_modele() -> SentenceTransformer:
    """Charge le modèle Sentence-BERT une seule fois et le met en cache.

    Returns:
        Modèle SentenceTransformer prêt à l'emploi.
    """
    global _modele
    if _modele is None:
        logger.info("Chargement du modèle Sentence-BERT : %s", SBERT_MODELE)
        _modele = SentenceTransformer(SBERT_MODELE)
    return _modele


def _tronquer(texte: str, max_chars: int = 2000) -> str:
    """Tronque le texte à une longueur raisonnable avant encodage.

    MiniLM-L12 est limité à 512 tokens. Un CV moyen dépasse rarement 400 tokens,
    mais on tronque à max_chars caractères par sécurité.

    Args:
        texte: Texte à tronquer.
        max_chars: Nombre maximal de caractères.

    Returns:
        Texte tronqué.
    """
    return texte[:max_chars] if len(texte) > max_chars else texte


def calculer_similarite_sbert(texte_cv: str, texte_offre: str) -> float:
    """Calcule la similarité sémantique Sentence-BERT entre un CV et une offre.

    Args:
        texte_cv: Texte brut du CV.
        texte_offre: Texte brut de l'offre d'emploi.

    Returns:
        Score de similarité dans [0, 1] (1 = textes sémantiquement identiques).
    """
    if not texte_cv or not texte_offre:
        logger.warning("SBERT : texte vide reçu, score = 0")
        return 0.0

    modele = _charger_modele()

    cv_tronque    = _tronquer(texte_cv)
    offre_tronquee = _tronquer(texte_offre)

    # Encodage des deux textes en une seule inférence (plus efficace)
    embeddings = modele.encode(
        [cv_tronque, offre_tronquee],
        convert_to_numpy=True,
        normalize_embeddings=True,   # L2-norm → cosine = produit scalaire
        show_progress_bar=False,
    )

    # Similarité cosinus (vecteurs déjà normalisés → produit scalaire)
    cosine = float(np.dot(embeddings[0], embeddings[1]))

    # Ramener de [-1, 1] à [0, 1]
    score = round((cosine + 1) / 2, 4)
    logger.debug("SBERT similarité cosinus : %.4f → score normalisé : %.4f", cosine, score)
    return score
