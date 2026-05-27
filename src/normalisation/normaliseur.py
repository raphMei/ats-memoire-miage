"""
Module de normalisation des compétences et des intitulés de poste.

Objectif : harmoniser les données extraites en Phase 2 pour que la comparaison
CV ↔ offre en Phase 4 ne soit pas faussée par des variations orthographiques
ou des synonymes (ex. "js" et "javascript", "chef de projet" et "project manager").

Deux fonctions principales :
- normaliser_competences(competences) : applique le dictionnaire de synonymes
  de compétences puis déduplique.
- normaliser_postes(intitule) : ramène un intitulé de poste à sa forme canonique
  définie dans SYNONYMES_POSTES.
"""

import logging
import re
from config import SYNONYMES_COMPETENCES, SYNONYMES_POSTES

logger = logging.getLogger(__name__)


def _nettoyer_chaine(texte: str) -> str:
    """Normalise une chaîne : minuscules, suppression des espaces superflus.

    Args:
        texte: Chaîne à nettoyer.

    Returns:
        Chaîne normalisée en minuscules sans espaces en tête/queue.
    """
    return texte.strip().lower()


def normaliser_competences(competences: list[str]) -> list[str]:
    """Normalise une liste de compétences via le dictionnaire de synonymes.

    Pour chaque compétence :
    1. Mise en minuscules.
    2. Remplacement par la forme canonique si un synonyme est trouvé dans
       SYNONYMES_COMPETENCES (ex. "js" → "javascript").
    3. Déduplication (un même terme normalisé n'apparaît qu'une fois).
    4. Tri alphabétique pour reproductibilité.

    Args:
        competences: Liste de compétences brutes issues du parser Phase 2.

    Returns:
        Liste normalisée, dédupliquée et triée alphabétiquement.
    """
    normalisees: set[str] = set()

    for comp in competences:
        comp_lower = _nettoyer_chaine(comp)
        # Recherche dans le dictionnaire de synonymes (clés en minuscules)
        forme_canonique = SYNONYMES_COMPETENCES.get(comp_lower, comp_lower)
        normalisees.add(forme_canonique)

    resultat = sorted(normalisees)
    logger.debug("Compétences normalisées : %d → %d termes", len(competences), len(resultat))
    return resultat


def normaliser_postes(intitule: str) -> str:
    """Normalise un intitulé de poste vers sa forme canonique française.

    Recherche l'intitulé (insensible à la casse) dans SYNONYMES_POSTES.
    Si trouvé, retourne la forme canonique. Sinon, retourne l'intitulé
    nettoyé tel quel.

    Args:
        intitule: Intitulé de poste brut (ex. "Software Developer", "dev full stack").

    Returns:
        Forme canonique (ex. "ingénieur logiciel") ou intitulé nettoyé.
    """
    if not intitule:
        return ""

    intitule_lower = _nettoyer_chaine(intitule)

    # Correspondance exacte d'abord
    if intitule_lower in SYNONYMES_POSTES:
        return SYNONYMES_POSTES[intitule_lower]

    # Correspondance partielle : le synonyme est contenu dans l'intitulé
    for synonyme, canonique in SYNONYMES_POSTES.items():
        if synonyme in intitule_lower:
            logger.debug("Poste '%s' → '%s' (correspondance partielle)", intitule, canonique)
            return canonique

    # Aucune correspondance : on retourne l'intitulé nettoyé
    return intitule_lower


def normaliser_nom(nom: str) -> str:
    """Nettoie le nom extrait par SpaCy pour supprimer le titre de poste collé.

    En Phase 2, SpaCy peut retourner "Alice Dupont Data Engineer" quand le
    titre de poste est sur la même ligne. Cette fonction tronque le nom au
    premier token qui ressemble à un intitulé de poste connu.

    Args:
        nom: Nom brut issu du parser Phase 2.

    Returns:
        Nom nettoyé (2 tokens maximum dans la plupart des cas).
    """
    if not nom:
        return ""

    # Mots-clés déclenchant la troncature (intitulés de postes et formules de recherche)
    _MOTS_POSTE = re.compile(
        r"\b(data|engineer|ingénieur|ingenieur|développeur|developpeur|analyste|"
        r"analyst|senior|junior|manager|chef|directeur|consultant|architecte|"
        r"devops|scientist|developer|backend|frontend|full.?stack|"
        r"recherche|alternance|stage|stagiaire|alternant)\b",
        re.IGNORECASE,
    )

    tokens = nom.split()
    # On cherche le premier token qui ressemble à un mot de poste
    for i, token in enumerate(tokens):
        if _MOTS_POSTE.match(token):
            # On garde uniquement les tokens précédents (le vrai nom)
            nom_tronque = " ".join(tokens[:i]).strip()
            if nom_tronque:
                logger.debug("Nom tronqué : '%s' → '%s'", nom, nom_tronque)
                return nom_tronque
            break

    # Heuristique de sécurité : max 3 tokens pour un nom de personne
    return " ".join(tokens[:3])
