"""
Module de calcul de la durée totale d'expérience professionnelle.

Problème : un candidat peut avoir occupé plusieurs postes en parallèle
(ex. mission freelance + CDI). Sommer naïvement les durées de chaque poste
surestime l'expérience réelle. Il faut fusionner les intervalles chevauchants.

Algorithme (fusion d'intervalles) :
    1. Trier les périodes par date de début.
    2. Parcourir les périodes : si la suivante chevauche la courante, étendre
       la période courante jusqu'à la date de fin la plus tardive.
    3. Sinon, fermer la période courante et en ouvrir une nouvelle.
    4. Sommer les durées des intervalles fusionnés.

Exemple :
    Périodes : [Jan 2020 → Déc 2020] + [Juil 2020 → Juin 2021]
    Sans fusion  : 12 + 12 = 24 mois
    Avec fusion  : Jan 2020 → Juin 2021 = 18 mois  ✓
"""

import logging
from datetime import date
from typing import Optional

logger = logging.getLogger(__name__)

# Type alias pour une période : (date_debut, date_fin)
Periode = tuple[date, date]


def _duree_mois(debut: date, fin: date) -> int:
    """Calcule la durée en mois entre deux dates (arrondi au mois inférieur).

    Args:
        debut: Date de début.
        fin: Date de fin (>= debut).

    Returns:
        Nombre entier de mois (>= 0).
    """
    delta = (fin.year - debut.year) * 12 + (fin.month - debut.month)
    return max(0, delta)


def fusionner_intervalles(periodes: list[Periode]) -> list[Periode]:
    """Fusionne les intervalles de dates chevauchants ou contigus.

    Args:
        periodes: Liste de tuples (date_debut, date_fin). Les dates de fin
                  doivent être >= dates de début. Les doublons sont acceptés.

    Returns:
        Liste d'intervalles disjoints et triés, sans chevauchement.

    Examples:
        >>> from datetime import date
        >>> p = [(date(2020,1,1), date(2020,12,1)), (date(2020,7,1), date(2021,6,1))]
        >>> fusionner_intervalles(p)
        [(date(2020, 1, 1), date(2021, 6, 1))]
    """
    if not periodes:
        return []

    # Filtrage des périodes invalides (fin < début)
    valides = [(d, f) for d, f in periodes if d <= f]
    if not valides:
        return []

    # Tri par date de début, puis par date de fin décroissante (pour les imbriqués)
    triees = sorted(valides, key=lambda p: (p[0], p[1]))

    fusionnees: list[Periode] = [triees[0]]

    for debut, fin in triees[1:]:
        dernier_debut, derniere_fin = fusionnees[-1]

        if debut <= derniere_fin:
            # Chevauchement ou contiguïté : on étend l'intervalle courant
            fusionnees[-1] = (dernier_debut, max(derniere_fin, fin))
        else:
            # Pas de chevauchement : nouvelle période indépendante
            fusionnees.append((debut, fin))

    logger.debug(
        "Fusion d'intervalles : %d périodes → %d intervalles distincts",
        len(periodes),
        len(fusionnees),
    )
    return fusionnees


def calculer_experience_mois(
    periodes: list[tuple[Optional[date], Optional[date]]],
    date_reference: Optional[date] = None,
) -> int:
    """Calcule la durée totale d'expérience en mois, sans double-comptage.

    Les périodes sans date de début sont ignorées. Les périodes sans date
    de fin sont considérées comme en cours (jusqu'à `date_reference`).

    Args:
        periodes: Liste de tuples (date_debut, date_fin). `date_fin` peut
                  être None pour les postes en cours.
        date_reference: Date de fin de référence pour les postes en cours.
                        Par défaut : date du jour.

    Returns:
        Durée totale en mois après fusion des chevauchements.

    Examples:
        >>> from datetime import date
        >>> p = [(date(2020,1,1), date(2020,12,1)), (date(2020,7,1), date(2021,6,1))]
        >>> calculer_experience_mois(p)
        18
    """
    aujourd_hui = date_reference or date.today()

    # Construction des périodes valides (avec résolution des dates de fin nulles)
    periodes_valides: list[Periode] = []
    for debut, fin in periodes:
        if debut is None:
            # Impossible de calculer sans date de début : on ignore
            logger.debug("Période ignorée : date de début manquante")
            continue
        fin_effective = fin if fin is not None else aujourd_hui
        periodes_valides.append((debut, fin_effective))

    if not periodes_valides:
        return 0

    intervalles = fusionner_intervalles(periodes_valides)
    total = sum(_duree_mois(d, f) for d, f in intervalles)

    logger.info(
        "Expérience totale calculée : %d mois (%d périodes → %d intervalles fusionnés)",
        total,
        len(periodes_valides),
        len(intervalles),
    )
    return total


def periodes_depuis_experiences(experiences: list) -> list[tuple[Optional[date], Optional[date]]]:
    """Extrait les tuples (date_debut, date_fin) depuis une liste d'Experience.

    Fonction utilitaire pour interfacer avec les objets Phase 2.

    Args:
        experiences: Liste d'objets `src.nlp_ner.profil.Experience`.

    Returns:
        Liste de tuples (date_debut, date_fin | None si en_cours).
    """
    return [
        (exp.date_debut, None if exp.en_cours else exp.date_fin)
        for exp in experiences
    ]
