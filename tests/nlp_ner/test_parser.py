"""
Tests unitaires pour src/nlp_ner/parser.py et src/nlp_ner/profil.py.

Cas couverts :
  - Extraction email, téléphone, compétences
  - Parsing de dates FR et EN (mois-année, intervalles)
  - ProfilCandidat : sérialisation/désérialisation JSON
  - Extraction sur CV simple (Carlos Garcia natif)
  - Extraction sur CV avec accents et reconversion (Fatima Benali)
  - Extraction sur CV développeur junior (Bob Martin, profil différent)
  - Texte vide → profil par défaut sans exception
  - Calcul de durée d'expérience
"""

import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from src.nlp_ner.parser import (
    _extraire_competences,
    _extraire_email,
    _extraire_experiences,
    _extraire_formations,
    _extraire_langues,
    _extraire_telephone,
    _parser_date_mois_annee,
    extraire_entites,
)
from src.nlp_ner.profil import Experience, Formation, ProfilCandidat
from config import DOSSIER_RESULTATS


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _lire_texte_phase1(nom: str) -> str:
    """Charge un texte extrait en Phase 1."""
    chemin = DOSSIER_RESULTATS / "phase1" / nom
    if not chemin.exists():
        pytest.skip(f"Fichier Phase 1 introuvable : {chemin}")
    return chemin.read_text(encoding="utf-8")


# ── Tests unitaires des fonctions utilitaires ─────────────────────────────────

class TestExtractionEmail:
    def test_email_standard(self):
        assert _extraire_email("Contact : alice.dupont@email.com | 07 23") == "alice.dupont@email.com"

    def test_email_absent(self):
        assert _extraire_email("Pas d'adresse ici") == ""

    def test_email_majuscules(self):
        assert _extraire_email("EMAIL: Alice@Example.COM").lower() == "alice@example.com"


class TestExtractionTelephone:
    def test_telephone_espace(self):
        tel = _extraire_telephone("06 12 34 56 78")
        assert "06" in tel and "78" in tel

    def test_telephone_point(self):
        tel = _extraire_telephone("06.98.76.54.32")
        assert tel != ""

    def test_telephone_absent(self):
        assert _extraire_telephone("Aucun numéro ici") == ""


class TestExtractionCompetences:
    def test_competences_trouvees(self):
        texte = "Expertise Python, SQL et Apache Spark. Utilisation de Docker et git."
        comps = _extraire_competences(texte)
        assert "python" in comps
        assert "sql" in comps
        assert "docker" in comps

    def test_competences_insensible_casse(self):
        comps = _extraire_competences("PYTHON et SPARK sont utilisés.")
        assert "python" in comps

    def test_pas_de_faux_positif_r(self):
        """'r' ne doit pas être détecté comme compétence dans 'spark'."""
        comps = _extraire_competences("apache spark")
        assert "r" not in comps

    def test_competences_vides(self):
        assert _extraire_competences("") == []


class TestParserDateMoisAnnee:
    def test_mois_fr_majuscule(self):
        d = _parser_date_mois_annee("Mars 2021")
        assert d == date(2021, 3, 1)

    def test_mois_fr_minuscule(self):
        d = _parser_date_mois_annee("janvier 2018")
        assert d == date(2018, 1, 1)

    def test_mois_fr_abrege(self):
        d = _parser_date_mois_annee("Sept. 2016")
        assert d == date(2016, 9, 1)

    def test_mois_en(self):
        d = _parser_date_mois_annee("June 2022")
        assert d == date(2022, 6, 1)

    def test_chaine_invalide(self):
        assert _parser_date_mois_annee("pas une date") is None

    def test_chaine_vide(self):
        assert _parser_date_mois_annee("") is None


class TestExtractionLangues:
    def test_langues_avec_niveaux_cecrl(self):
        texte = "Anglais : C2 (courant) | Espagnol : C1 | Français : langue maternelle"
        langues = _extraire_langues(texte)
        assert langues.get("anglais") == "C2"
        assert langues.get("espagnol") == "C1"

    def test_langue_maternelle(self):
        langues = _extraire_langues("Arabe : langue maternelle")
        assert "arabe" in langues

    def test_pas_de_langue(self):
        assert _extraire_langues("Aucune mention de langue ici.") == {}


class TestExtractionExperiences:
    def test_experience_simple(self):
        texte = (
            "Data Engineer Senior — DataFlow SAS, Paris\n"
            "Mars 2021 – Aujourd'hui\n"
            "Conception de pipelines Spark."
        )
        exps = _extraire_experiences(texte)
        assert len(exps) >= 1
        assert exps[0].en_cours is True
        assert exps[0].date_debut == date(2021, 3, 1)

    def test_experience_terminee(self):
        texte = (
            "Data Engineer — Analytique Corp, Lyon\n"
            "Janvier 2018 – Fevrier 2021\n"
            "ETL Python."
        )
        exps = _extraire_experiences(texte)
        assert len(exps) >= 1
        assert exps[0].en_cours is False
        assert exps[0].date_fin == date(2021, 2, 1)

    def test_plusieurs_experiences(self):
        texte = (
            "Poste A — Société X, Paris\n"
            "Mars 2021 – Aujourd'hui\n"
            "Description A.\n"
            "Poste B — Société Y, Lyon\n"
            "Janvier 2018 – Fevrier 2021\n"
            "Description B."
        )
        exps = _extraire_experiences(texte)
        assert len(exps) == 2


class TestExtractionFormations:
    def test_master(self):
        texte = "Master 2 Informatique — Université Paris-Saclay (2016)"
        forms = _extraire_formations(texte)
        assert len(forms) >= 1
        assert forms[0].annee_fin == 2016

    def test_bts(self):
        texte = "BTS Systèmes Numériques — Lycée Lavoisier, Paris (2023)"
        forms = _extraire_formations(texte)
        assert len(forms) >= 1

    def test_bootcamp(self):
        texte = "Bootcamp Data Engineering — DataScientest (6 mois, 2022-2023)"
        forms = _extraire_formations(texte)
        assert len(forms) >= 1
        assert forms[0].annee_fin == 2022


# ── Tests ProfilCandidat ──────────────────────────────────────────────────────

class TestProfilCandidat:
    def test_serialisation_deserialisation(self):
        """Le cycle to_dict → from_dict doit être sans perte."""
        profil = ProfilCandidat(
            nom="Alice Dupont",
            email="alice@email.com",
            competences=["python", "sql"],
            experiences=[
                Experience(
                    titre_poste="Data Engineer",
                    entreprise="TechData",
                    date_debut=date(2022, 6, 1),
                    en_cours=True,
                )
            ],
            formations=[Formation("Master Informatique", "Lyon 1", 2021)],
            langues={"anglais": "C1"},
        )
        data = profil.to_dict()
        json_str = json.dumps(data, ensure_ascii=False, default=str)
        data2 = json.loads(json_str)
        profil2 = ProfilCandidat.from_dict(data2)
        assert profil2.nom == "Alice Dupont"
        assert profil2.competences == ["python", "sql"]
        assert profil2.experiences[0].en_cours is True

    def test_duree_experience_en_cours(self):
        exp = Experience(
            titre_poste="Dev",
            entreprise="X",
            date_debut=date(2023, 1, 1),
            en_cours=True,
        )
        assert (exp.duree_mois() or 0) > 0

    def test_duree_experience_dates_nulles(self):
        exp = Experience(titre_poste="Dev", entreprise="X")
        assert exp.duree_mois() is None

    def test_experience_totale_mois(self):
        profil = ProfilCandidat(
            experiences=[
                Experience("A", "X", date_debut=date(2020, 1, 1), date_fin=date(2021, 1, 1)),
                Experience("B", "Y", date_debut=date(2021, 6, 1), en_cours=False, date_fin=date(2022, 6, 1)),
            ]
        )
        assert profil.experience_totale_mois() == 24


# ── Tests d'intégration sur CV réels ─────────────────────────────────────────

class TestIntegrationCVReels:
    def test_cv_carlos_garcia(self):
        texte = _lire_texte_phase1("CV1_Carlos_Garcia_DataEngineer.txt")
        profil = extraire_entites(texte, "CV1_Carlos_Garcia_DataEngineer.txt")
        assert "garcia" in profil.nom.lower(), f"Nom attendu contient 'Garcia', obtenu: {profil.nom}"
        assert "carlos.garcia@email.com" == profil.email
        assert "python" in profil.competences
        assert len(profil.experiences) >= 2
        assert len(profil.formations) >= 1
        assert profil.langues.get("anglais") in ("C2", "C2 (courant)", "C2 courant")

    def test_cv_fatima_benali_accents_reconversion(self):
        """CV avec accents et profil atypique (reconversion)."""
        texte = _lire_texte_phase1("CV5_Fatima_Benali_Reconversion_Data.txt")
        profil = extraire_entites(texte, "CV5_Fatima_Benali_Reconversion_Data.txt")
        assert profil.email == "fatima.benali@email.com"
        assert "python" in profil.competences
        assert "arabe" in profil.langues or "francais" in profil.langues

    def test_cv_bob_martin_junior(self):
        """CV junior : moins d'expériences, compétences différentes."""
        texte = _lire_texte_phase1("CV4_Bob_Martin_DevPython_Junior.txt")
        profil = extraire_entites(texte, "CV4_Bob_Martin_DevPython_Junior.txt")
        assert profil.email == "bob.martin@email.com"
        assert "python" in profil.competences
        assert len(profil.experiences) >= 1

    def test_texte_vide_retourne_profil_par_defaut(self):
        """Un texte vide ne doit pas lever d'exception."""
        profil = extraire_entites("", "vide.txt")
        assert isinstance(profil, ProfilCandidat)
        assert profil.nom == ""
        assert profil.competences == []
