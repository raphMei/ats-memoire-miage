"""
Scoring par règles pondérées avec critères knock-out.

Principe : on décompose la correspondance en sous-critères mesurables,
chacun pondéré selon son importance pour le poste. Un critère "knock-out"
peut ramener le score global à 0 si le candidat ne satisfait pas un prérequis
absolument indispensable (ex. maîtrise d'un langage imposé).

Structure d'une offre attendue par ce module (dict Python) :
    {
        "competences_requises": ["python", "sql", "apache spark"],
        "competences_bonus":    ["dbt", "docker"],
        "competences_knockout": ["python", "sql"],   # sous-ensemble de requises
        "exp_min_mois":         36,                  # 0 = pas de seuil
        "exp_max_mois":         84,                  # 0 = pas de plafond
        "niveau_formation_min": 5,                   # 0 = pas de prérequis (bac+5 → 5)
        "langues_requises":     {"anglais": "B2"},
    }
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ── Pondérations des critères ─────────────────────────────────────────────────
# Somme = 1.0 (score final normalisé dans [0,1])
POIDS_COMPETENCES_REQUISES = 0.40
POIDS_COMPETENCES_BONUS    = 0.10
POIDS_EXPERIENCE           = 0.25
POIDS_FORMATION            = 0.10
POIDS_LANGUES              = 0.15

# Niveau de formation : bac = 0, bac+2 = 2, bac+3 = 3, bac+5 = 5, bac+8 = 8
_MOTS_FORMATION_NIVEAU: dict[str, int] = {
    "baccalauréat": 0, "baccalaureat": 0, "bac": 0,
    "bts": 2, "dut": 2, "but": 2,
    "licence": 3, "bachelor": 3,
    "master": 5, "ingénieur": 5, "ingenieur": 5, "mba": 5,
    "doctorat": 8, "phd": 8,
    "bootcamp": 2,  # formation intensive assimilée bac+2
}


@dataclass
class OffreEmploi:
    """Représentation structurée d'une offre d'emploi pour le scoring par règles.

    Attributes:
        titre: Intitulé du poste.
        competences_requises: Compétences indispensables (normalisées).
        competences_bonus: Compétences appréciées mais non bloquantes.
        competences_knockout: Sous-ensemble de requises → score 0 si absentes.
        exp_min_mois: Expérience minimale requise en mois (0 = aucun prérequis).
        exp_max_mois: Expérience maximale souhaitée (0 = aucun plafond).
        niveau_formation_min: Niveau bac+ minimal requis (0 = aucun).
        langues_requises: Dictionnaire langue → niveau minimal CECRL.
        texte_brut: Texte complet de l'offre (pour TF-IDF / BM25 / SBERT).
    """
    titre: str = ""
    competences_requises: list[str] = field(default_factory=list)
    competences_bonus: list[str] = field(default_factory=list)
    competences_knockout: list[str] = field(default_factory=list)
    exp_min_mois: int = 0
    exp_max_mois: int = 0
    niveau_formation_min: int = 0
    langues_requises: dict[str, str] = field(default_factory=dict)
    texte_brut: str = ""


def _score_competences(
    cv_comps: list[str],
    requises: list[str],
    bonus: list[str],
) -> tuple[float, float]:
    """Calcule les scores de correspondance pour les compétences.

    Args:
        cv_comps: Compétences normalisées du candidat.
        requises: Compétences requises de l'offre.
        bonus: Compétences bonus de l'offre.

    Returns:
        Tuple (score_requises, score_bonus) dans [0, 1].
    """
    cv_set = set(cv_comps)

    # Score compétences requises : taux de couverture
    if requises:
        presentes = cv_set.intersection(requises)
        score_req = len(presentes) / len(requises)
    else:
        score_req = 1.0

    # Score compétences bonus : chaque bonus vaut un bonus partiel (plafonné à 1)
    if bonus:
        presentes_bonus = cv_set.intersection(bonus)
        score_bonus = min(len(presentes_bonus) / len(bonus), 1.0)
    else:
        score_bonus = 0.0

    return score_req, score_bonus


def _score_experience(exp_cv_mois: int, exp_min_mois: int, exp_max_mois: int) -> float:
    """Score la correspondance expérience candidat / fourchette offre.

    En-dessous du min → score proportionnel. Dans la fourchette → 1.0.
    Au-dessus du max → légère pénalité (surqualification).

    Args:
        exp_cv_mois: Expérience du candidat en mois.
        exp_min_mois: Expérience minimale requise (0 = aucun prérequis).
        exp_max_mois: Expérience maximale souhaitée (0 = aucun plafond).

    Returns:
        Score dans [0, 1].
    """
    if exp_min_mois == 0 and exp_max_mois == 0:
        return 1.0  # Pas de contrainte

    if exp_min_mois > 0 and exp_cv_mois < exp_min_mois:
        # Sous le minimum : score proportionnel (0 si 0 mois)
        return round(exp_cv_mois / exp_min_mois, 4)

    if exp_max_mois > 0 and exp_cv_mois > exp_max_mois:
        # Légère pénalité surqualification : 0.85 fixe
        return 0.85

    return 1.0


def _score_formation(formations: list, niveau_min: int) -> float:
    """Score la correspondance formation / niveau requis.

    Args:
        formations: Liste d'objets Formation (avec attribut `intitule`).
        niveau_min: Niveau bac+ minimum requis.

    Returns:
        Score dans [0, 1].
    """
    if niveau_min == 0:
        return 1.0

    niveau_max_cv = 0
    for f in formations:
        intitule_lower = f.intitule.lower()
        for mot, niveau in _MOTS_FORMATION_NIVEAU.items():
            if mot in intitule_lower:
                niveau_max_cv = max(niveau_max_cv, niveau)

    if niveau_max_cv >= niveau_min:
        return 1.0
    if niveau_max_cv == 0:
        return 0.5  # Formation non détectée : neutre
    return round(niveau_max_cv / niveau_min, 4)


def _score_langues(cv_langues: dict[str, str], langues_requises: dict[str, str]) -> float:
    """Score la correspondance langues candidat / langues requises.

    Ordre des niveaux CECRL : A1 < A2 < B1 < B2 < C1 < C2.

    Args:
        cv_langues: Dictionnaire {langue: niveau} du candidat.
        langues_requises: Dictionnaire {langue: niveau_min} de l'offre.

    Returns:
        Score dans [0, 1] (1 si toutes les langues requises sont satisfaites).
    """
    if not langues_requises:
        return 1.0

    _ORDRE_NIVEAUX = {"a1": 1, "a2": 2, "b1": 3, "b2": 4, "c1": 5, "c2": 6,
                      "maternelle": 6, "langue maternelle": 6, "natif": 6, "native": 6,
                      "courant": 5, "professionnel": 4, "intermédiaire": 3, "intermediaire": 3}

    satisfaites = 0
    for langue, niveau_requis in langues_requises.items():
        niveau_cv_str = cv_langues.get(langue.lower(), "")
        rang_cv = _ORDRE_NIVEAUX.get(niveau_cv_str.lower(), 0)
        rang_requis = _ORDRE_NIVEAUX.get(niveau_requis.lower(), 0)
        if rang_cv >= rang_requis:
            satisfaites += 1

    return satisfaites / len(langues_requises)


def scorer_regles(
    profil_cv,
    offre: OffreEmploi,
    exp_cv_mois: Optional[int] = None,
) -> dict[str, float]:
    """Calcule le score par règles pondérées entre un CV normalisé et une offre.

    Applique d'abord les critères knock-out : si une compétence indispensable
    est absente, le score global est immédiatement 0.0.

    Args:
        profil_cv: ProfilCandidat normalisé (Phase 3).
        offre: Offre d'emploi structurée.
        exp_cv_mois: Durée d'expérience en mois (calculée par Phase 3).
                     Si None, utilise `profil_cv.experience_totale_mois()`.

    Returns:
        Dictionnaire avec les scores détaillés et le score global :
        {
            "score_global": float,
            "knock_out": bool,
            "competences_requises": float,
            "competences_bonus": float,
            "experience": float,
            "formation": float,
            "langues": float,
            "competences_manquantes": list[str],
        }
    """
    cv_comps = profil_cv.competences  # déjà normalisées
    cv_set = set(cv_comps)

    # ── Critères knock-out ────────────────────────────────────────────────────
    comps_ko_manquantes = [c for c in offre.competences_knockout if c not in cv_set]
    if comps_ko_manquantes:
        logger.debug(
            "Knock-out pour %s : compétences manquantes %s",
            getattr(profil_cv, "nom", "?"),
            comps_ko_manquantes,
        )
        return {
            "score_global": 0.0,
            "knock_out": True,
            "competences_requises": 0.0,
            "competences_bonus": 0.0,
            "experience": 0.0,
            "formation": 0.0,
            "langues": 0.0,
            "competences_manquantes": comps_ko_manquantes,
        }

    # ── Calcul des sous-scores ────────────────────────────────────────────────
    s_req, s_bonus = _score_competences(cv_comps, offre.competences_requises, offre.competences_bonus)

    if exp_cv_mois is None:
        exp_cv_mois = profil_cv.experience_totale_mois()
    s_exp = _score_experience(exp_cv_mois, offre.exp_min_mois, offre.exp_max_mois)

    s_form = _score_formation(profil_cv.formations, offre.niveau_formation_min)
    s_lang = _score_langues(profil_cv.langues, offre.langues_requises)

    # Compétences requises manquantes (pour le rapport)
    comps_manquantes = [c for c in offre.competences_requises if c not in cv_set]

    # ── Score global pondéré ──────────────────────────────────────────────────
    score_global = (
        POIDS_COMPETENCES_REQUISES * s_req
        + POIDS_COMPETENCES_BONUS    * s_bonus
        + POIDS_EXPERIENCE           * s_exp
        + POIDS_FORMATION            * s_form
        + POIDS_LANGUES              * s_lang
    )

    logger.debug(
        "Score règles %s : global=%.3f (comps=%.2f, bonus=%.2f, exp=%.2f, form=%.2f, lang=%.2f)",
        getattr(profil_cv, "nom", "?"),
        score_global, s_req, s_bonus, s_exp, s_form, s_lang,
    )

    return {
        "score_global": round(score_global, 4),
        "knock_out": False,
        "competences_requises": round(s_req, 4),
        "competences_bonus": round(s_bonus, 4),
        "experience": round(s_exp, 4),
        "formation": round(s_form, 4),
        "langues": round(s_lang, 4),
        "competences_manquantes": comps_manquantes,
    }
