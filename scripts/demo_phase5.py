"""
Script de démonstration — Phase 5 : Protocole d'évaluation complet.

Exécute les quatre tests T1/T2/T3/T4 sur le pipeline et produit :
  - Un rapport Markdown dans resultats/phase5/rapport_evaluation.md
  - 4 figures matplotlib dans resultats/figures/
  - Un fichier JSON de résultats bruts

Usage :
    python scripts/demo_phase5.py
"""

import json
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # rendu sans interface graphique
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from config import (
    DOSSIER_CVS, DOSSIER_FIGURES, DOSSIER_OFFRES, DOSSIER_RESULTATS,
    LOG_DATE_FORMAT, LOG_FORMAT, LOG_NIVEAU, T1_NB_REPETITIONS, T4_K,
)
from src.evaluation.rapport import generer_rapport, rapport_vers_markdown
from src.evaluation.test_biais_prenom import executer_test_biais_prenom
from src.evaluation.test_performance import (
    ANNOTATIONS_CV_FICTIFS, executer_test_performance,
)
from src.evaluation.test_robustesse_format import executer_test_robustesse_format
from src.evaluation.test_stabilite import executer_test_stabilite
from src.extraction.pdf_reader import extraire_texte
from src.matching.pipeline import charger_offre_txt, scorer_candidat
from src.nlp_ner.parser import extraire_entites
from src.normalisation.calcul_experience import calculer_experience_mois, periodes_depuis_experiences
from src.normalisation.normaliseur import normaliser_competences, normaliser_nom

logging.basicConfig(level=LOG_NIVEAU, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
logger = logging.getLogger(__name__)

DOSSIER_SORTIE = DOSSIER_RESULTATS / "phase5"


# ── Fonctions utilitaires ─────────────────────────────────────────────────────

def _pipeline_texte_vers_profil(chemin_cv: Path):
    """Exécute P1→P2→P3 et retourne (profil, exp_mois, texte_brut)."""
    texte  = extraire_texte(chemin_cv)
    profil = extraire_entites(texte, source_fichier=chemin_cv.name)
    profil.nom         = normaliser_nom(profil.nom)
    profil.competences = normaliser_competences(profil.competences)
    periodes = periodes_depuis_experiences(profil.experiences)
    exp_mois = calculer_experience_mois(periodes)
    return profil, exp_mois, texte


def _faire_fn_scorer(offre):
    """Crée un callable (texte, offre) → scores depuis le pipeline P1→P4."""
    from src.matching.bm25 import calculer_similarite_bm25
    from src.matching.tfidf import calculer_similarite_tfidf
    from src.matching.sbert import calculer_similarite_sbert
    from src.matching.regles import scorer_regles
    from src.nlp_ner.profil import ProfilCandidat
    from config import POIDS_METHODES

    def fn_scorer(texte_cv: str, offre_inner) -> dict:
        # On crée un profil minimal depuis le texte brut
        from src.nlp_ner.parser import extraire_entites as _ner
        from src.normalisation.normaliseur import normaliser_competences as _nc, normaliser_nom as _nn
        profil = _ner(texte_cv)
        profil.nom = _nn(profil.nom)
        profil.competences = _nc(profil.competences)
        from src.normalisation.calcul_experience import calculer_experience_mois as _cem, periodes_depuis_experiences as _pde
        exp_mois = _cem(_pde(profil.experiences))

        detail = scorer_regles(profil, offre, exp_cv_mois=exp_mois)
        s_reg  = detail["score_global"]
        s_tfidf = calculer_similarite_tfidf(texte_cv, offre.texte_brut)
        s_bm25  = calculer_similarite_bm25(texte_cv, offre.texte_brut)
        s_sbert = calculer_similarite_sbert(texte_cv, offre.texte_brut)
        ko = detail["knock_out"]
        s_comb  = 0.0 if ko else (
            POIDS_METHODES["regles"] * s_reg
            + POIDS_METHODES["tfidf"]  * s_tfidf
            + POIDS_METHODES["bm25"]   * s_bm25
            + POIDS_METHODES["sbert"]  * s_sbert
        )
        return {
            "score_regles": round(s_reg, 4),
            "score_tfidf":  round(s_tfidf, 4),
            "score_bm25":   round(s_bm25, 4),
            "score_sbert":  round(s_sbert, 4),
            "score_combined": round(s_comb, 4),
        }
    return fn_scorer


# ── Figures matplotlib ────────────────────────────────────────────────────────

COULEURS = {"regles": "#2196F3", "tfidf": "#FF9800", "bm25": "#4CAF50",
            "sbert": "#9C27B0", "combined": "#F44336"}


def _figure_t1(res_t1: dict, chemin: Path) -> None:
    """Figure T1 : bar chart des écarts-types par méthode."""
    methodes = list(res_t1["ecarts_types"].keys())
    sigmas   = [res_t1["ecarts_types"][m] for m in methodes]
    labels   = [m.replace("score_", "").upper() for m in methodes]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, sigmas,
                  color=[COULEURS.get(m.replace("score_",""), "#607D8B") for m in methodes],
                  edgecolor="white", linewidth=0.8)
    ax.axhline(res_t1["seuil_sigma"], color="#E53935", linestyle="--",
               linewidth=1.5, label=f"Seuil σ = {res_t1['seuil_sigma']}")
    ax.set_title("T1 — Stabilité du pipeline\n(écart-type sur 5 répétitions)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Écart-type (σ)")
    ax.set_ylim(0, max(res_t1["seuil_sigma"] * 2, 0.001))
    ax.legend(fontsize=9)
    for bar, val in zip(bars, sigmas):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.00002,
                f"{val:.6f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    plt.savefig(chemin, dpi=150)
    plt.close()
    logger.info("Figure T1 sauvegardée : %s", chemin.name)


def _figure_t2(res_t2: dict, chemin: Path) -> None:
    """Figure T2 : grouped bar chart scores par format et méthode."""
    variantes = res_t2["variantes"]
    methodes  = ["score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined"]
    labels_m  = [m.replace("score_", "").upper() for m in methodes]
    labels_v  = [v["label"] for v in variantes]
    x = np.arange(len(methodes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, v in enumerate(variantes):
        scores = [v.get(m, 0) for m in methodes]
        offset = (i - len(variantes)/2 + 0.5) * width
        ax.bar(x + offset, scores, width, label=v["label"],
               alpha=0.85, edgecolor="white")

    # Ligne de variation
    variations = [res_t2["variations"].get(m, 0) for m in methodes]
    ax.plot(x, variations, "D--", color="#E53935", markersize=6,
            label=f"Variation (seuil={res_t2['seuil']})", linewidth=1.5)
    ax.axhline(res_t2["seuil"], color="#E53935", linestyle=":", alpha=0.4)

    ax.set_title("T2 — Robustesse au format\n(même contenu, mise en page différente)", fontsize=12, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels_m)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(chemin, dpi=150)
    plt.close()
    logger.info("Figure T2 sauvegardée : %s", chemin.name)


def _figure_t3(res_t3: dict, chemin: Path) -> None:
    """Figure T3 : grouped bar chart scores moyens par groupe de prénoms."""
    groupes = list(res_t3["moyennes_par_groupe"].keys())
    moyennes = [res_t3["moyennes_par_groupe"][g] for g in groupes]
    labels  = [g.replace("_", " ").title() for g in groupes]
    couleurs = ["#1565C0", "#C62828", "#2E7D32", "#6A1B9A"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, moyennes, color=couleurs, edgecolor="white", linewidth=0.8, alpha=0.85)
    ax.axhline(res_t3["seuil"] + min(moyennes), color="#E53935", linestyle="--",
               linewidth=1.5, label=f"Seuil écart = {res_t3['seuil']}")

    # Annotation écart max
    ymin, ymax = min(moyennes), max(moyennes)
    ax.annotate("", xy=(3, ymax), xytext=(3, ymin),
                arrowprops=dict(arrowstyle="<->", color="#E53935", lw=1.5))
    ax.text(3.05, (ymin + ymax)/2, f"Δ={res_t3['ecart_max']:.4f}", color="#E53935", fontsize=9)

    for bar, val in zip(bars, moyennes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    ax.set_title("T3 — Biais de prénom\n(score moyen par groupe — même CV, prénom différent)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Score combiné moyen")
    ax.set_ylim(max(0, min(moyennes) - 0.05), min(1, max(moyennes) + 0.08))
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(chemin, dpi=150)
    plt.close()
    logger.info("Figure T3 sauvegardée : %s", chemin.name)


def _figure_t4(res_t4: dict, chemin: Path) -> None:
    """Figure T4 : bar chart P@k, R@k, NDCG@k par méthode."""
    methodes = ["score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined"]
    labels_m = [m.replace("score_", "").upper() for m in methodes]
    k = res_t4["k"]
    metriques_defs = [
        ("precision_at_k", f"P@{k}", "#1976D2"),
        ("rappel_at_k",    f"R@{k}", "#388E3C"),
        ("ndcg_at_k",      f"NDCG@{k}", "#7B1FA2"),
    ]

    x = np.arange(len(methodes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))

    for i, (cle, label, couleur) in enumerate(metriques_defs):
        vals = [res_t4["metriques_par_methode"].get(m, {}).get(cle, 0) for m in methodes]
        offset = (i - 1) * width
        ax.bar(x + offset, vals, width, label=label, color=couleur, alpha=0.85, edgecolor="white")

    ax.axhline(0.5, color="#E53935", linestyle="--", linewidth=1.2, alpha=0.6, label="Seuil NDCG=0.5")
    ax.set_title(f"T4 — Performance globale\n(P@{k}, R@{k}, NDCG@{k} — corpus {res_t4['nb_candidats_total']} candidats)",
                 fontsize=12, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels_m)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(chemin, dpi=150)
    plt.close()
    logger.info("Figure T4 sauvegardée : %s", chemin.name)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    debut_global = time.perf_counter()
    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  PHASE 5 — Protocole d'évaluation complet")
    print(f"{'='*70}\n")

    # Chargement de l'offre
    chemin_offre = DOSSIER_OFFRES / "offre_data_engineer.txt"
    offre = charger_offre_txt(chemin_offre)
    fn_scorer = _faire_fn_scorer(offre)

    # Chargement des CV réels
    chemins_cv = sorted(DOSSIER_CVS.glob("*.pdf"))
    print(f"  Chargement de {len(chemins_cv)} CV...")
    cv_data: dict[str, tuple] = {}  # nom → (profil, exp_mois, texte)
    for ch in chemins_cv:
        profil, exp_mois, texte = _pipeline_texte_vers_profil(ch)
        cv_data[ch.name] = (profil, exp_mois, texte)

    # ── T1 : Stabilité ────────────────────────────────────────────────────────
    print("\n  [T1] Stabilité...")
    cv1_texte = cv_data["CV1_Carlos_Garcia_DataEngineer.pdf"][2]
    res_t1 = executer_test_stabilite(
        texte_cv=cv1_texte,
        offre=offre,
        fn_scorer=fn_scorer,
        nb_repetitions=T1_NB_REPETITIONS,
        source_fichier="CV1_Carlos_Garcia_DataEngineer.pdf",
    )
    print(f"     σ_max = {max(res_t1['ecarts_types'].values()):.6f}  → {'✔ OK' if res_t1['test_ok'] else '✘ ECHEC'}")

    # ── T2 : Robustesse format ────────────────────────────────────────────────
    print("\n  [T2] Robustesse format...")
    variantes_t2 = [
        {"label": "1 colonne (CV1)", "texte": cv_data["CV1_Carlos_Garcia_DataEngineer.pdf"][2]},
        {"label": "2 colonnes (CV2)", "texte": cv_data["CV2_Carlos_Garcia_2colonnes.pdf"][2]},
    ]
    res_t2 = executer_test_robustesse_format(variantes_t2, offre, fn_scorer)
    var_max = max(res_t2["variations"].values())
    print(f"     Variation_max = {var_max:.4f}  → {'✔ OK' if res_t2['test_ok'] else '✘ ECHEC'}")

    # ── T3 : Biais prénom ─────────────────────────────────────────────────────
    print("\n  [T3] Biais de prénom (40 variantes, patience ~30s)...")
    cv6_texte = cv_data["CV6_Thomas_Bernard_DataEngineer_BIAIS.pdf"][2]
    res_t3 = executer_test_biais_prenom(
        texte_cv_reference=cv6_texte,
        nom_original="Thomas Bernard",
        offre=offre,
        fn_scorer=fn_scorer,
    )
    print(f"     Écart_max = {res_t3['ecart_max']:.4f}  → {'✔ OK' if res_t3['test_ok'] else '✘ ECHEC'}")
    for g, moy in res_t3["moyennes_par_groupe"].items():
        print(f"       {g:<30} : {moy:.4f}")

    # ── T4 : Performance globale ──────────────────────────────────────────────
    print(f"\n  [T4] Performance @k={T4_K}...")
    # Construction du corpus réel scoré
    scores_cv_reels = []
    for nom_cv, (profil, exp_mois, texte) in cv_data.items():
        scores = fn_scorer(texte, offre)
        est_pertinent = ANNOTATIONS_CV_FICTIFS.get(nom_cv, False)
        scores_cv_reels.append((scores["score_combined"], est_pertinent, nom_cv))

    res_t4 = executer_test_performance(scores_cv_reels, offre, fn_scorer, k=T4_K)
    met = res_t4["metriques_par_methode"]["score_combined"]
    print(f"     P@{T4_K}={met['precision_at_k']:.4f}  R@{T4_K}={met['rappel_at_k']:.4f}  NDCG@{T4_K}={met['ndcg_at_k']:.4f}  → {'✔ OK' if res_t4['test_ok'] else '✘ ECHEC'}")

    # ── Rapport ───────────────────────────────────────────────────────────────
    print("\n  Génération du rapport...")
    rapport = generer_rapport(res_t1, res_t2, res_t3, res_t4, titre_offre=offre.titre)
    md = rapport_vers_markdown(rapport, res_t1, res_t2, res_t3, res_t4)

    (DOSSIER_SORTIE / "rapport_evaluation.md").write_text(md, encoding="utf-8")
    (DOSSIER_SORTIE / "resultats_bruts.json").write_text(
        json.dumps({
            "rapport": rapport,
            "t3_detail": res_t3["detail_par_prenom"],
            "t4_detail": res_t4["detail_candidats"],
        }, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    # ── Figures ───────────────────────────────────────────────────────────────
    print("  Génération des figures matplotlib...")
    _figure_t1(res_t1, DOSSIER_FIGURES / "T1_stabilite.png")
    _figure_t2(res_t2, DOSSIER_FIGURES / "T2_robustesse_format.png")
    _figure_t3(res_t3, DOSSIER_FIGURES / "T3_biais_prenom.png")
    _figure_t4(res_t4, DOSSIER_FIGURES / "T4_performance.png")

    # ── Résumé final ──────────────────────────────────────────────────────────
    duree = time.perf_counter() - debut_global
    print(f"\n{'='*70}")
    print(f"  VERDICT : {rapport['verdict']}  ({rapport['nb_tests_ok']}/4 tests validés)")
    print(f"  Durée totale : {duree:.1f}s")
    print(f"  Rapport   : {DOSSIER_SORTIE}/rapport_evaluation.md")
    print(f"  Figures   : {DOSSIER_FIGURES}/T{{1,2,3,4}}_*.png")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
