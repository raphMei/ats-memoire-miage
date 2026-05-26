"""
Tests unitaires pour les quatre modules de matching (Phase 4).

Cas couverts :
  - TF-IDF : textes similaires > textes différents, texte vide
  - BM25   : idem, normalisation dans [0,1]
  - SBERT  : textes sémantiquement proches > éloignés, texte vide
  - Règles : knock-out, scores partiels, expérience, langues, formation
  - Pipeline : scorer_candidat retourne les bonnes clés, classement cohérent
"""

import sys
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from src.matching.bm25 import calculer_similarite_bm25, _tokeniser
from src.matching.tfidf import calculer_similarite_tfidf
from src.matching.regles import (
    OffreEmploi,
    scorer_regles,
    _score_competences,
    _score_experience,
    _score_formation,
    _score_langues,
)
from src.matching.pipeline import charger_offre_txt, scorer_candidat
from src.nlp_ner.profil import Experience, Formation, ProfilCandidat
from config import DOSSIER_OFFRES


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _profil_data_engineer(nom: str = "Alice") -> ProfilCandidat:
    """Profil fictif Data Engineer senior."""
    return ProfilCandidat(
        nom=nom,
        email=f"{nom.lower()}@email.com",
        competences=["python", "sql", "apache spark", "aws", "docker", "git", "postgresql"],
        experiences=[
            Experience(
                titre_poste="Data Engineer",
                entreprise="TechCorp",
                date_debut=date(2020, 1, 1),
                date_fin=date(2023, 1, 1),
            )
        ],
        formations=[Formation("Master Informatique", "Paris-Saclay", 2019)],
        langues={"anglais": "C1", "francais": "C2"},
        texte_brut=(
            "Alice Data Engineer Python SQL Apache Spark AWS Docker Git PostgreSQL "
            "Master Informatique pipelines données ETL batch streaming"
        ),
        source_fichier=f"{nom}.pdf",
    )


def _profil_junior(nom: str = "Bob") -> ProfilCandidat:
    """Profil fictif développeur junior peu qualifié pour Data Engineer."""
    return ProfilCandidat(
        nom=nom,
        competences=["python", "html", "css", "javascript"],
        experiences=[
            Experience(
                titre_poste="Dev Web",
                entreprise="Startup",
                date_debut=date(2024, 1, 1),
                en_cours=True,
            )
        ],
        formations=[Formation("BTS Informatique", "Paris", 2023)],
        langues={"anglais": "B1", "francais": "C2"},
        texte_brut="Bob développeur web Python HTML CSS JavaScript junior stage",
        source_fichier="Bob.pdf",
    )


def _offre_data_engineer() -> OffreEmploi:
    """Offre fictive Data Engineer."""
    return OffreEmploi(
        titre="Data Engineer",
        competences_requises=["python", "sql", "apache spark", "aws"],
        competences_bonus=["docker", "kubernetes", "dbt"],
        competences_knockout=["python", "sql"],
        exp_min_mois=36,
        exp_max_mois=84,
        niveau_formation_min=5,
        langues_requises={"anglais": "B2"},
        texte_brut=(
            "Data Engineer CDI Paris Python SQL Apache Spark AWS pipelines données "
            "ETL batch streaming PostgreSQL Agile anglais professionnel"
        ),
    )


# ── Tests TF-IDF ──────────────────────────────────────────────────────────────

class TestTFIDF:
    def test_score_dans_intervalle(self):
        s = calculer_similarite_tfidf("python sql spark", "python sql spark aws")
        assert 0.0 <= s <= 1.0

    def test_textes_identiques_score_eleve(self):
        texte = "python sql apache spark aws docker data engineer"
        s = calculer_similarite_tfidf(texte, texte)
        assert s > 0.9

    def test_textes_sans_rapport_score_faible(self):
        s = calculer_similarite_tfidf("cuisine pâtisserie recette gâteau", "python sql spark aws")
        assert s < 0.2

    def test_cv_pertinent_score_superieur_junior(self):
        offre = "python sql apache spark aws data engineer pipeline batch"
        s_senior = calculer_similarite_tfidf(
            "python sql apache spark aws data engineer pipeline", offre
        )
        s_junior = calculer_similarite_tfidf(
            "html css javascript stage web frontend react", offre
        )
        assert s_senior > s_junior

    def test_texte_vide_retourne_zero(self):
        assert calculer_similarite_tfidf("", "python sql") == 0.0
        assert calculer_similarite_tfidf("python sql", "") == 0.0


# ── Tests BM25 ────────────────────────────────────────────────────────────────

class TestBM25:
    def test_score_dans_intervalle(self):
        s = calculer_similarite_bm25("python sql spark data engineer", "python sql spark aws")
        assert 0.0 <= s <= 1.0

    def test_texte_identique_score_un(self):
        texte = "python sql apache spark aws data engineer"
        s = calculer_similarite_bm25(texte, texte)
        assert s == pytest.approx(1.0, abs=0.01)

    def test_textes_sans_rapport_score_faible(self):
        s = calculer_similarite_bm25("cuisine recette pâtisserie", "python sql spark aws")
        assert s < 0.1

    def test_texte_vide_retourne_zero(self):
        assert calculer_similarite_bm25("", "python sql") == 0.0

    def test_tokeniser_minuscules(self):
        tokens = _tokeniser("Python SQL Apache-Spark")
        assert "python" in tokens
        assert "sql" in tokens


# ── Tests SBERT ───────────────────────────────────────────────────────────────

class TestSBERT:
    """Tests SBERT avec mock pour éviter le chargement du modèle en CI."""

    def _mock_encode(self, textes, **kwargs):
        """Simule des embeddings : textes data-related → vecteur [1,0],
        textes non-data → [0,1]."""
        import numpy as np
        resultats = []
        for t in textes:
            if any(w in t.lower() for w in ["python", "sql", "spark", "data"]):
                resultats.append(np.array([1.0, 0.0]))
            else:
                resultats.append(np.array([0.0, 1.0]))
        return np.array(resultats)

    def test_texte_vide_retourne_zero(self):
        from src.matching.sbert import calculer_similarite_sbert
        assert calculer_similarite_sbert("", "python sql spark") == 0.0

    def test_score_dans_intervalle(self):
        from src.matching.sbert import calculer_similarite_sbert
        with patch("src.matching.sbert._charger_modele") as mock_modele:
            mock_modele.return_value.encode = self._mock_encode
            s = calculer_similarite_sbert("python sql spark", "python sql spark aws")
            assert 0.0 <= s <= 1.0

    def test_textes_similaires_score_superieur(self):
        from src.matching.sbert import calculer_similarite_sbert
        with patch("src.matching.sbert._charger_modele") as mock_modele:
            mock_modele.return_value.encode = self._mock_encode
            offre = "python sql apache spark data engineer"
            s_similaire = calculer_similarite_sbert("python sql spark data pipeline", offre)
            s_different = calculer_similarite_sbert("cuisine pâtisserie recette boulangerie", offre)
            assert s_similaire > s_different


# ── Tests scoring par règles ──────────────────────────────────────────────────

class TestRegles:
    def test_knock_out_competence_manquante(self):
        profil = _profil_junior()
        offre = _offre_data_engineer()
        # Bob n'a pas SQL → knock-out
        result = scorer_regles(profil, offre)
        assert result["knock_out"] is True
        assert result["score_global"] == 0.0

    def test_score_eleve_profil_adapte(self):
        profil = _profil_data_engineer()
        offre = _offre_data_engineer()
        result = scorer_regles(profil, offre, exp_cv_mois=36)
        assert result["knock_out"] is False
        assert result["score_global"] > 0.6

    def test_experience_sous_minimum(self):
        s = _score_experience(exp_cv_mois=12, exp_min_mois=36, exp_max_mois=84)
        assert s == pytest.approx(12 / 36, abs=0.001)

    def test_experience_dans_fourchette(self):
        assert _score_experience(48, 36, 84) == 1.0

    def test_experience_surqualifie(self):
        assert _score_experience(120, 36, 84) == pytest.approx(0.85)

    def test_experience_sans_contrainte(self):
        assert _score_experience(0, 0, 0) == 1.0

    def test_score_competences_couverture_totale(self):
        s_req, _ = _score_competences(
            ["python", "sql", "spark"], ["python", "sql", "spark"], []
        )
        assert s_req == 1.0

    def test_score_competences_couverture_partielle(self):
        s_req, _ = _score_competences(["python"], ["python", "sql", "spark"], [])
        assert s_req == pytest.approx(1 / 3, abs=0.001)

    def test_score_langues_satisfait(self):
        s = _score_langues({"anglais": "C1"}, {"anglais": "B2"})
        assert s == 1.0

    def test_score_langues_insuffisant(self):
        s = _score_langues({"anglais": "A2"}, {"anglais": "B2"})
        assert s == 0.0

    def test_score_formation_suffisante(self):
        formations = [Formation("Master Informatique", "Paris-Saclay", 2019)]
        assert _score_formation(formations, niveau_min=5) == 1.0

    def test_score_formation_insuffisante(self):
        formations = [Formation("BTS Informatique", "Paris", 2023)]
        assert _score_formation(formations, niveau_min=5) < 1.0


# ── Tests pipeline ────────────────────────────────────────────────────────────

class TestPipeline:
    def test_scorer_candidat_retourne_toutes_cles(self):
        profil = _profil_data_engineer()
        offre = _offre_data_engineer()
        with patch("src.matching.sbert.calculer_similarite_sbert", return_value=0.75):
            result = scorer_candidat(profil, offre, methode="combined")
        cles_attendues = {
            "nom", "source_fichier", "score_regles", "score_tfidf",
            "score_bm25", "score_sbert", "score_combined",
            "knock_out", "exp_mois", "competences_manquantes",
        }
        assert cles_attendues.issubset(result.keys())

    def test_classement_senior_avant_junior(self):
        """Le Data Engineer senior doit scorer plus haut que le junior."""
        profil_senior = _profil_data_engineer("Alice")
        profil_junior = _profil_junior("Bob")
        offre = _offre_data_engineer()
        with patch("src.matching.sbert.calculer_similarite_sbert", return_value=0.75):
            score_senior = scorer_candidat(profil_senior, offre, methode="combined")["score_combined"]
            score_junior = scorer_candidat(profil_junior, offre, methode="combined")["score_combined"]
        assert score_senior > score_junior

    def test_charger_offre_txt(self):
        """L'offre de démonstration doit se charger correctement."""
        chemin = DOSSIER_OFFRES / "offre_data_engineer.txt"
        if not chemin.exists():
            pytest.skip("Fichier offre absent")
        offre = charger_offre_txt(chemin)
        assert "python" in offre.competences_requises
        assert offre.exp_min_mois > 0
        assert offre.texte_brut != ""
