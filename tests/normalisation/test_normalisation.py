"""
Tests unitaires pour src/normalisation/normaliseur.py
et src/normalisation/calcul_experience.py.

Cas couverts :
  - Normalisation de compétences : synonymes, déduplication, tri
  - Normalisation de postes : correspondance exacte, partielle, inconnue
  - Nettoyage de noms (troncature du titre de poste)
  - Fusion d'intervalles : cas nominal, chevauchement, imbrication, contigus
  - Calcul d'expérience : cas simple, chevauchement, dates manquantes,
    poste en cours, liste vide
"""

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from src.normalisation.calcul_experience import (
    calculer_experience_mois,
    fusionner_intervalles,
    periodes_depuis_experiences,
)
from src.normalisation.normaliseur import (
    normaliser_competences,
    normaliser_nom,
    normaliser_postes,
)
from src.nlp_ner.profil import Experience


# ── Tests normaliser_competences ─────────────────────────────────────────────

class TestNormaliserCompetences:
    def test_synonyme_js_vers_javascript(self):
        assert "javascript" in normaliser_competences(["js"])

    def test_synonyme_sklearn(self):
        result = normaliser_competences(["sklearn"])
        assert "scikit-learn" in result

    def test_synonyme_k8s(self):
        assert "kubernetes" in normaliser_competences(["k8s"])

    def test_deduplication(self):
        """"js" et "javascript" doivent donner un seul terme."""
        result = normaliser_competences(["js", "javascript"])
        assert result.count("javascript") == 1

    def test_tri_alphabetique(self):
        result = normaliser_competences(["python", "aws", "docker"])
        assert result == sorted(result)

    def test_terme_inconnu_conserve(self):
        """Un terme absent du dictionnaire est conservé tel quel."""
        result = normaliser_competences(["graphql"])
        assert "graphql" in result

    def test_liste_vide(self):
        assert normaliser_competences([]) == []

    def test_insensibilite_casse(self):
        result = normaliser_competences(["JS", "Python"])
        assert "javascript" in result
        assert "python" in result


# ── Tests normaliser_postes ───────────────────────────────────────────────────

class TestNormaliserPostes:
    def test_correspondance_exacte_fr(self):
        assert normaliser_postes("chef de projet") == "chef de projet"

    def test_correspondance_exacte_en(self):
        assert normaliser_postes("software engineer") == "ingénieur logiciel"

    def test_correspondance_partielle(self):
        """"senior software engineer" doit mapper via "software engineer"."""
        result = normaliser_postes("senior software engineer")
        assert result == "ingénieur logiciel"

    def test_devops(self):
        assert normaliser_postes("devops engineer") == "ingénieur devops"

    def test_sre(self):
        assert normaliser_postes("sre") == "ingénieur devops"

    def test_insensibilite_casse(self):
        assert normaliser_postes("Software Engineer") == "ingénieur logiciel"

    def test_poste_inconnu_retourne_minuscules(self):
        result = normaliser_postes("Ninja du Code")
        assert result == "ninja du code"

    def test_chaine_vide(self):
        assert normaliser_postes("") == ""


# ── Tests normaliser_nom ──────────────────────────────────────────────────────

class TestNormaliserNom:
    def test_nom_propre_inchange(self):
        assert normaliser_nom("Carlos Garcia") == "Carlos Garcia"

    def test_troncature_titre_poste(self):
        """'Alice Dupont Data Engineer' → 'Alice Dupont'."""
        assert normaliser_nom("Alice Dupont Data Engineer") == "Alice Dupont"

    def test_troncature_senior(self):
        assert normaliser_nom("Thomas Bernard Data Engineer Senior") == "Thomas Bernard"

    def test_troncature_developpeur(self):
        result = normaliser_nom("Bob Martin Developpeur Python")
        assert result == "Bob Martin"

    def test_nom_vide(self):
        assert normaliser_nom("") == ""

    def test_nom_un_seul_token(self):
        assert normaliser_nom("Garcia") == "Garcia"


# ── Tests fusionner_intervalles ───────────────────────────────────────────────

class TestFusionnerIntervalles:
    def test_liste_vide(self):
        assert fusionner_intervalles([]) == []

    def test_une_periode(self):
        p = [(date(2020, 1, 1), date(2021, 1, 1))]
        assert fusionner_intervalles(p) == p

    def test_periodes_disjointes(self):
        """Deux périodes sans chevauchement restent distinctes."""
        p = [
            (date(2018, 1, 1), date(2019, 12, 1)),
            (date(2021, 1, 1), date(2022, 6, 1)),
        ]
        result = fusionner_intervalles(p)
        assert len(result) == 2

    def test_chevauchement_partiel(self):
        """Jan 2020 → Déc 2020 + Juil 2020 → Juin 2021 → Jan 2020 → Juin 2021."""
        p = [
            (date(2020, 1, 1), date(2020, 12, 1)),
            (date(2020, 7, 1), date(2021, 6, 1)),
        ]
        result = fusionner_intervalles(p)
        assert len(result) == 1
        assert result[0] == (date(2020, 1, 1), date(2021, 6, 1))

    def test_periode_imbrique(self):
        """Une période complètement incluse dans une autre."""
        p = [
            (date(2019, 1, 1), date(2022, 1, 1)),
            (date(2020, 6, 1), date(2021, 6, 1)),
        ]
        result = fusionner_intervalles(p)
        assert len(result) == 1
        assert result[0] == (date(2019, 1, 1), date(2022, 1, 1))

    def test_trois_periodes_en_cascade(self):
        """A→B + B→C + C→D fusionnent en A→D."""
        p = [
            (date(2018, 1, 1), date(2019, 6, 1)),
            (date(2019, 3, 1), date(2020, 6, 1)),
            (date(2020, 4, 1), date(2021, 6, 1)),
        ]
        result = fusionner_intervalles(p)
        assert len(result) == 1
        assert result[0][0] == date(2018, 1, 1)
        assert result[0][1] == date(2021, 6, 1)

    def test_periodes_dans_desordre(self):
        """L'ordre d'entrée ne doit pas changer le résultat."""
        p = [
            (date(2021, 1, 1), date(2022, 6, 1)),
            (date(2018, 1, 1), date(2019, 12, 1)),
        ]
        result = fusionner_intervalles(p)
        assert len(result) == 2
        assert result[0][0] == date(2018, 1, 1)

    def test_periode_invalide_ignoree(self):
        """Une période avec fin < début doit être ignorée silencieusement."""
        p = [
            (date(2020, 1, 1), date(2021, 1, 1)),
            (date(2022, 6, 1), date(2021, 1, 1)),  # invalide
        ]
        result = fusionner_intervalles(p)
        assert len(result) == 1


# ── Tests calculer_experience_mois ───────────────────────────────────────────

class TestCalculerExperienceMois:
    def test_une_periode_simple(self):
        """Jan 2020 → Jan 2021 = 12 mois."""
        p = [(date(2020, 1, 1), date(2021, 1, 1))]
        assert calculer_experience_mois(p) == 12

    def test_deux_periodes_disjointes(self):
        """12 + 12 = 24 mois."""
        p = [
            (date(2018, 1, 1), date(2019, 1, 1)),
            (date(2020, 1, 1), date(2021, 1, 1)),
        ]
        assert calculer_experience_mois(p) == 24

    def test_chevauchement_ne_double_pas(self):
        """Chevauchement de 6 mois : résultat 18 mois au lieu de 24."""
        p = [
            (date(2020, 1, 1), date(2020, 12, 1)),
            (date(2020, 7, 1), date(2021, 6, 1)),
        ]
        assert calculer_experience_mois(p) == 17  # jan→jun2021 = 17 mois

    def test_date_debut_nulle_ignoree(self):
        """Une période sans date de début est ignorée."""
        p = [
            (None, date(2021, 1, 1)),
            (date(2021, 1, 1), date(2022, 1, 1)),
        ]
        assert calculer_experience_mois(p) == 12

    def test_date_fin_nulle_poste_en_cours(self):
        """date_fin=None → utilise date_reference."""
        p = [(date(2020, 1, 1), None)]
        ref = date(2022, 1, 1)
        assert calculer_experience_mois(p, date_reference=ref) == 24

    def test_liste_vide(self):
        assert calculer_experience_mois([]) == 0

    def test_toutes_dates_nulles(self):
        assert calculer_experience_mois([(None, None)]) == 0


# ── Tests periodes_depuis_experiences ────────────────────────────────────────

class TestPeriodesDepuisExperiences:
    def test_extraction_periodes(self):
        exps = [
            Experience("A", "X", date_debut=date(2020, 1, 1), date_fin=date(2021, 1, 1)),
            Experience("B", "Y", date_debut=date(2021, 6, 1), en_cours=True),
        ]
        periodes = periodes_depuis_experiences(exps)
        assert periodes[0] == (date(2020, 1, 1), date(2021, 1, 1))
        assert periodes[1] == (date(2021, 6, 1), None)  # en_cours → None

    def test_liste_vide(self):
        assert periodes_depuis_experiences([]) == []
