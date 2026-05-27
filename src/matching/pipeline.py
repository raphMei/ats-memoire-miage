"""
Pipeline de matching candidat-offre — combinaison des quatre méthodes.

Ce module orchestre les quatre approches de scoring et les combine selon
des pondérations configurables (config.POIDS_METHODES).

Méthodes disponibles :
    "regles"  — Scoring par règles pondérées (src.matching.regles)
    "tfidf"   — Similarité cosinus TF-IDF   (src.matching.tfidf)
    "bm25"    — Score BM25 normalisé        (src.matching.bm25)
    "sbert"   — Similarité Sentence-BERT    (src.matching.sbert)
    "combined"— Combinaison pondérée des quatre
"""

import logging
from pathlib import Path
from typing import Literal

from config import POIDS_METHODES
from src.matching.bm25 import calculer_similarite_bm25
from src.matching.regles import OffreEmploi, scorer_regles
from src.matching.sbert import calculer_similarite_sbert
from src.matching.tfidf import calculer_similarite_tfidf
from src.normalisation.calcul_experience import (
    calculer_experience_mois,
    periodes_depuis_experiences,
)
from src.normalisation.normaliseur import normaliser_competences, normaliser_nom, normaliser_postes

logger = logging.getLogger(__name__)

# Type alias pour les méthodes acceptées
MethodeMatching = Literal["regles", "tfidf", "bm25", "sbert", "combined"]


def charger_offre_txt(chemin: Path) -> OffreEmploi:
    """Charge une offre d'emploi depuis un fichier texte structuré.

    Le fichier doit contenir des lignes avec des marqueurs reconnus :
      TITRE :, COMPETENCES REQUISES, COMPETENCES APPRÉCIÉES, etc.

    Args:
        chemin: Chemin vers le fichier .txt de l'offre.

    Returns:
        OffreEmploi structurée prête pour le scoring par règles.
    """
    import re

    texte = Path(chemin).read_text(encoding="utf-8")

    # ── Extraction du titre ────────────────────────────────────────────────────
    m_titre = re.search(r"TITRE\s*[:\-]\s*(.+)", texte, re.IGNORECASE)
    titre = m_titre.group(1).strip() if m_titre else ""

    # ── Extraction des compétences (sections à tirets/bullets) ────────────────
    def _extraire_liste_section(texte: str, marqueur: str) -> list[str]:
        """Extrait les items d'une section commençant par `marqueur`."""
        pattern = rf"{re.escape(marqueur)}.*?\n((?:[-•*–]\s*.+\n?)+)"
        m = re.search(pattern, texte, re.IGNORECASE | re.DOTALL)
        if not m:
            return []
        bloc = m.group(1)
        items = re.findall(r"[-•*–]\s*(.+)", bloc)
        return [i.strip() for i in items if i.strip()]

    lignes_requises = _extraire_liste_section(texte, "COMPÉTENCES REQUISES")
    lignes_bonus    = _extraire_liste_section(texte, "COMPÉTENCES APPRÉCIÉES")

    # Normalisation : extraire les termes techniques de chaque ligne
    def _normaliser_ligne_comp(ligne: str) -> list[str]:
        """Extrait et normalise les compétences d'une ligne de l'offre."""
        from config import COMPETENCES_TECHNIQUES
        ligne_lower = ligne.lower()
        trouvees = []
        for comp in COMPETENCES_TECHNIQUES:
            pattern = rf"(?<![a-z]){re.escape(comp.lower())}(?![a-z0-9])"
            if re.search(pattern, ligne_lower):
                trouvees.append(comp.lower())
        return trouvees

    comps_requises: list[str] = []
    for ligne in lignes_requises:
        comps_requises.extend(_normaliser_ligne_comp(ligne))
    comps_requises = list(dict.fromkeys(comps_requises))  # déduplique sans trier

    comps_bonus: list[str] = []
    for ligne in lignes_bonus:
        comps_bonus.extend(_normaliser_ligne_comp(ligne))
    comps_bonus = list(dict.fromkeys(comps_bonus))

    # Compétences knock-out : les 2 premières de la liste requises (heuristique)
    comps_knockout = comps_requises[:2] if len(comps_requises) >= 2 else comps_requises

    # ── Expérience ────────────────────────────────────────────────────────────
    m_exp = re.search(r"(\d+)\s*[àa]\s*(\d+)\s*ans", texte, re.IGNORECASE)
    exp_min_mois = int(m_exp.group(1)) * 12 if m_exp else 0
    exp_max_mois = int(m_exp.group(2)) * 12 if m_exp else 0

    # ── Niveau de formation ───────────────────────────────────────────────────
    m_bac = re.search(r"Bac\s*\+\s*(\d)", texte, re.IGNORECASE)
    niveau_form = int(m_bac.group(1)) if m_bac else 0

    # ── Langues requises ─────────────────────────────────────────────────────
    langues: dict[str, str] = {}
    m_lang = re.search(
        r"(anglais|français|francais|espagnol)\s+(?:professionnel|courant|requis)",
        texte, re.IGNORECASE,
    )
    if m_lang:
        # "anglais professionnel" → B2
        langues[m_lang.group(1).lower()] = "B2"

    logger.info(
        "Offre chargée : '%s' | %d comps requises | %d bonus | exp %d-%d mois",
        titre, len(comps_requises), len(comps_bonus), exp_min_mois, exp_max_mois,
    )

    return OffreEmploi(
        titre=titre,
        competences_requises=comps_requises,
        competences_bonus=comps_bonus,
        competences_knockout=comps_knockout,
        exp_min_mois=exp_min_mois,
        exp_max_mois=exp_max_mois,
        niveau_formation_min=niveau_form,
        langues_requises=langues,
        texte_brut=texte,
    )


def scorer_candidat(
    profil_cv,
    offre: OffreEmploi,
    methode: MethodeMatching = "combined",
    exp_cv_mois: int = 0,
) -> dict:
    """Calcule le score de correspondance entre un candidat et une offre.

    Args:
        profil_cv: ProfilCandidat normalisé (Phase 3).
        offre: OffreEmploi structurée (issue de `charger_offre_txt` ou construite manuellement).
        methode: Méthode à utiliser parmi "regles", "tfidf", "bm25", "sbert", "combined".
        exp_cv_mois: Expérience en mois calculée en Phase 3 (0 = recalculé ici).

    Returns:
        Dictionnaire de scores :
        {
            "nom": str,
            "source_fichier": str,
            "score_regles": float,
            "score_tfidf": float,
            "score_bm25": float,
            "score_sbert": float,
            "score_combined": float,
            "knock_out": bool,
            "exp_mois": int,
            "competences_manquantes": list[str],
            "detail_regles": dict,
        }
    """
    # Expérience (recalcul si non fournie)
    if exp_cv_mois == 0:
        periodes = periodes_depuis_experiences(profil_cv.experiences)
        exp_cv_mois = calculer_experience_mois(periodes)

    texte_cv = profil_cv.texte_brut

    # ── Scoring règles ────────────────────────────────────────────────────────
    detail_regles = scorer_regles(profil_cv, offre, exp_cv_mois=exp_cv_mois)
    score_regles  = detail_regles["score_global"]
    knock_out     = detail_regles["knock_out"]

    # En cas de knock-out, tous les scores lexicaux restent calculés
    # (utile pour le mémoire : montrer que le knock-out est indépendant de la similarité textuelle)

    # ── Scoring TF-IDF ────────────────────────────────────────────────────────
    score_tfidf = 0.0
    if methode in ("tfidf", "combined"):
        score_tfidf = calculer_similarite_tfidf(texte_cv, offre.texte_brut)

    # ── Scoring BM25 ─────────────────────────────────────────────────────────
    score_bm25 = 0.0
    if methode in ("bm25", "combined"):
        score_bm25 = calculer_similarite_bm25(texte_cv, offre.texte_brut)

    # ── Scoring SBERT ─────────────────────────────────────────────────────────
    score_sbert = 0.0
    if methode in ("sbert", "combined"):
        score_sbert = calculer_similarite_sbert(texte_cv, offre.texte_brut)

    # ── Score combiné ─────────────────────────────────────────────────────────
    if knock_out:
        score_combined = 0.0
    else:
        score_combined = (
            POIDS_METHODES["regles"] * score_regles
            + POIDS_METHODES["tfidf"]  * score_tfidf
            + POIDS_METHODES["bm25"]   * score_bm25
            + POIDS_METHODES["sbert"]  * score_sbert
        )

    logger.info(
        "Score %s : règles=%.3f | tfidf=%.3f | bm25=%.3f | sbert=%.3f | combined=%.3f%s",
        getattr(profil_cv, "nom", "?"),
        score_regles, score_tfidf, score_bm25, score_sbert, score_combined,
        " [KO]" if knock_out else "",
    )

    return {
        "nom": normaliser_nom(getattr(profil_cv, "nom", "")),
        "source_fichier": getattr(profil_cv, "source_fichier", ""),
        "score_regles":   round(score_regles, 4),
        "score_tfidf":    round(score_tfidf, 4),
        "score_bm25":     round(score_bm25, 4),
        "score_sbert":    round(score_sbert, 4),
        "score_combined": round(score_combined, 4),
        "knock_out":      knock_out,
        "exp_mois":       exp_cv_mois,
        "competences_manquantes": detail_regles.get("competences_manquantes", []),
        "detail_regles":  detail_regles,
    }
