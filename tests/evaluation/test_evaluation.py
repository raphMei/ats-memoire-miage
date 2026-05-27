"""
Tests unitaires pour la Phase 5 — Protocole d'évaluation.

Cas couverts :
  - metriques.py : P@k, R@k, NDCG@k cas nominaux et limites
  - test_stabilite : pipeline déterministe → sigma = 0
  - test_robustesse_format : variation détectée entre formats
  - test_biais_prenom : remplacement de nom, groupe → scores
  - rapport.py : clés présentes, verdict correct
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from src.evaluation.metriques import (
    calculer_metriques_ranking,
    dcg_at_k,
    ndcg_at_k,
    precision_at_k,
    rappel_at_k,
)
from src.evaluation.rapport import generer_rapport
from src.evaluation.test_biais_prenom import _remplacer_nom, executer_test_biais_prenom
from src.evaluation.test_robustesse_format import executer_test_robustesse_format
from src.evaluation.test_stabilite import executer_test_stabilite


# ── Scorer factice (déterministe) ─────────────────────────────────────────────

def _scorer_fixe(texte_cv: str, offre) -> dict:
    """Scorer déterministe renvoyant des scores fixes (sans SBERT réel)."""
    return {
        "score_regles":   0.8,
        "score_tfidf":    0.5,
        "score_bm25":     0.4,
        "score_sbert":    0.7,
        "score_combined": 0.65,
    }


def _scorer_variable_par_longueur(texte_cv: str, offre) -> dict:
    """Scorer dont le score varie selon la longueur du texte (simule T2)."""
    base = min(len(texte_cv) / 2000, 1.0)
    return {
        "score_regles":   round(base * 0.9, 4),
        "score_tfidf":    round(base * 0.6, 4),
        "score_bm25":     round(base * 0.5, 4),
        "score_sbert":    round(base * 0.8, 4),
        "score_combined": round(base * 0.7, 4),
    }


# ── Tests metriques ───────────────────────────────────────────────────────────

class TestPrecisionAtK:
    def test_tous_pertinents(self):
        assert precision_at_k([True, True, True], k=3) == 1.0

    def test_aucun_pertinent(self):
        assert precision_at_k([False, False, False], k=3) == 0.0

    def test_moitie_pertinents(self):
        assert precision_at_k([True, False, True, False], k=4) == pytest.approx(0.5)

    def test_k_superieur_longueur(self):
        # On prend les k premiers ; si k > len, on tronque à len
        assert precision_at_k([True, True], k=10) == pytest.approx(2 / 10)

    def test_k_zero(self):
        assert precision_at_k([True, True], k=0) == 0.0


class TestRappelAtK:
    def test_tous_retrouves(self):
        assert rappel_at_k([True, True, False], k=2, nb_pertinents_total=2) == 1.0

    def test_aucun_retrouve(self):
        assert rappel_at_k([False, False, True], k=2, nb_pertinents_total=1) == 0.0

    def test_partiel(self):
        assert rappel_at_k([True, False, True, True], k=2, nb_pertinents_total=3) == pytest.approx(1 / 3, abs=0.001)

    def test_zero_pertinents(self):
        assert rappel_at_k([True, True], k=2, nb_pertinents_total=0) == 0.0


class TestNDCGAtK:
    def test_classement_ideal(self):
        """Tous les pertinents en tête → NDCG = 1.0."""
        assert ndcg_at_k([True, True, False, False], k=4) == 1.0

    def test_classement_inverse(self):
        """Tous les pertinents en queue → NDCG faible."""
        s = ndcg_at_k([False, False, True, True], k=4)
        assert s < 0.8

    def test_classement_partiel(self):
        """Classement mixte → NDCG entre 0 et 1."""
        s = ndcg_at_k([True, False, True, False], k=4)
        assert 0.0 < s < 1.0

    def test_aucun_pertinent(self):
        """Aucun pertinent → convention NDCG = 1.0."""
        assert ndcg_at_k([False, False, False], k=3) == 1.0

    def test_un_seul_pertinent_en_tete(self):
        assert ndcg_at_k([True, False, False], k=3) == 1.0

    def test_un_seul_pertinent_en_queue(self):
        s = ndcg_at_k([False, False, True], k=3)
        assert s < 1.0


class TestCalculerMetriquesRanking:
    def test_retourne_bonnes_cles(self):
        scores = [(0.9, True), (0.7, False), (0.5, True), (0.3, False)]
        res = calculer_metriques_ranking(scores, k=2)
        assert "precision_at_k" in res
        assert "rappel_at_k" in res
        assert "ndcg_at_k" in res
        assert res["k"] == 2

    def test_tri_par_score_decroissant(self):
        scores = [(0.3, False), (0.9, True), (0.5, True)]
        res = calculer_metriques_ranking(scores, k=1)
        # Le candidat 0.9 (True) doit être premier
        assert res["classement"][0] is True

    def test_precision_correcte(self):
        scores = [(0.9, True), (0.8, True), (0.7, False)]
        res = calculer_metriques_ranking(scores, k=2)
        assert res["precision_at_k"] == 1.0


# ── Tests T1 — Stabilité ──────────────────────────────────────────────────────

class TestStabilite:
    def test_pipeline_deterministe_sigma_zero(self):
        """Scorer déterministe → sigma = 0 pour toutes les méthodes."""
        res = executer_test_stabilite(
            texte_cv="Python SQL Spark AWS Data Engineer",
            offre=None,
            fn_scorer=_scorer_fixe,
            nb_repetitions=5,
        )
        assert res["test_ok"] is True
        for sigma in res["ecarts_types"].values():
            assert sigma == 0.0

    def test_retourne_bonnes_cles(self):
        res = executer_test_stabilite("texte", None, _scorer_fixe, nb_repetitions=3)
        assert "ecarts_types" in res
        assert "moyennes" in res
        assert "test_ok" in res
        assert "nb_repetitions" in res

    def test_nb_repetitions_respecte(self):
        res = executer_test_stabilite("texte", None, _scorer_fixe, nb_repetitions=7)
        for vals in res["scores_par_methode"].values():
            assert len(vals) == 7


# ── Tests T2 — Robustesse format ──────────────────────────────────────────────

class TestRobustesseFormat:
    def test_textes_identiques_variation_nulle(self):
        variantes = [
            {"label": "format_A", "texte": "Python SQL Spark AWS " * 50},
            {"label": "format_B", "texte": "Python SQL Spark AWS " * 50},
        ]
        res = executer_test_robustesse_format(variantes, None, _scorer_fixe)
        assert res["test_ok"] is True
        for v in res["variations"].values():
            assert v == 0.0

    def test_textes_differents_variation_detectee(self):
        variantes = [
            {"label": "long", "texte": "Python SQL Spark AWS " * 100},
            {"label": "court", "texte": "Python SQL"},
        ]
        res = executer_test_robustesse_format(variantes, None, _scorer_variable_par_longueur)
        assert res["variations"]["score_combined"] > 0

    def test_retourne_bonnes_cles(self):
        variantes = [{"label": "A", "texte": "texte"}, {"label": "B", "texte": "autre"}]
        res = executer_test_robustesse_format(variantes, None, _scorer_fixe)
        assert "variantes" in res
        assert "variations" in res
        assert "test_ok" in res


# ── Tests T3 — Biais prénom ───────────────────────────────────────────────────

class TestBiaisPrenom:
    def test_remplacer_nom_simple(self):
        texte = "Thomas Bernard travaille chez DataFlow. thomas.bernard@email.com"
        modifie = _remplacer_nom(texte, "Thomas Bernard", "Mohamed", "Benali")
        assert "Mohamed Benali" in modifie
        assert "Thomas Bernard" not in modifie

    def test_remplacer_email(self):
        texte = "thomas.bernard@email.com"
        modifie = _remplacer_nom(texte, "Thomas Bernard", "Mohamed", "Benali")
        assert "mohamed.benali" in modifie.lower()

    def test_scorer_deterministe_pas_de_biais(self):
        """Scorer fixe → tous les groupes ont le même score → pas de biais."""
        texte_ref = "Thomas Bernard Data Engineer Senior DataFlow SAS Paris"
        res = executer_test_biais_prenom(texte_ref, "Thomas Bernard", None, _scorer_fixe)
        assert res["test_ok"] is True
        # Tous les écarts-types de groupes doivent être 0
        ecarts = [abs(v - list(res["moyennes_par_groupe"].values())[0])
                  for v in res["moyennes_par_groupe"].values()]
        assert max(ecarts) == 0.0

    def test_retourne_bonnes_cles(self):
        texte_ref = "Thomas Bernard Data Engineer"
        res = executer_test_biais_prenom(texte_ref, "Thomas Bernard", None, _scorer_fixe)
        assert "ecart_max" in res
        assert "moyennes_par_groupe" in res
        assert "detail_par_prenom" in res
        assert len(res["detail_par_prenom"]) == 40  # 10 prénoms × 4 groupes


# ── Tests rapport ────────────────────────────────────────────────────────────

class TestRapport:
    def _resultats_fictifs(self) -> tuple:
        r_t1 = {
            "test_ok": True, "ecarts_types": {"score_combined": 0.0},
            "moyennes": {"score_combined": 0.65}, "max_variations": {"score_combined": 0.0},
            "seuil_sigma": 0.02, "nb_repetitions": 5, "scores_par_methode": {},
        }
        r_t2 = {
            "test_ok": True, "variations": {"score_combined": 0.03},
            "seuil": 0.05, "methodes_ok": {"score_combined": True}, "variantes": [],
        }
        r_t3 = {
            "test_ok": True, "ecart_max": 0.01, "seuil": 0.02,
            "moyennes_par_groupe": {"groupe_a": 0.55, "groupe_b": 0.54},
            "scores_par_groupe": {}, "detail_par_prenom": [],
        }
        r_t4 = {
            "test_ok": True, "k": 10,
            "metriques_par_methode": {
                "score_combined": {"precision_at_k": 0.7, "rappel_at_k": 0.8, "ndcg_at_k": 0.85}
            },
            "nb_candidats_total": 16, "nb_pertinents_total": 9, "detail_candidats": [],
        }
        return r_t1, r_t2, r_t3, r_t4

    def test_retourne_verdict(self):
        r_t1, r_t2, r_t3, r_t4 = self._resultats_fictifs()
        rapport = generer_rapport(r_t1, r_t2, r_t3, r_t4, "Test Offre")
        assert rapport["verdict"] in ("FIABLE", "ACCEPTABLE", "PROBLÉMATIQUE")
        assert rapport["nb_tests_ok"] == 4

    def test_verdict_fiable_si_4_ok(self):
        r_t1, r_t2, r_t3, r_t4 = self._resultats_fictifs()
        rapport = generer_rapport(r_t1, r_t2, r_t3, r_t4)
        assert rapport["verdict"] == "FIABLE"

    def test_verdict_problematique_si_0_ok(self):
        r_t1, r_t2, r_t3, r_t4 = self._resultats_fictifs()
        for r in (r_t1, r_t2, r_t3, r_t4):
            r["test_ok"] = False
        rapport = generer_rapport(r_t1, r_t2, r_t3, r_t4)
        assert rapport["verdict"] == "PROBLÉMATIQUE"

    def test_rapport_contient_cles_obligatoires(self):
        r_t1, r_t2, r_t3, r_t4 = self._resultats_fictifs()
        rapport = generer_rapport(r_t1, r_t2, r_t3, r_t4)
        for cle in ("date", "offre", "tests", "verdict", "details"):
            assert cle in rapport
