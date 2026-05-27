"""
Script de démonstration — Phase 4 : Matching candidat-offre.

Pipeline complet P1→P2→P3→P4 :
  1. Extraction PDF (Phase 1)
  2. NER (Phase 2)
  3. Normalisation (Phase 3)
  4. Scoring par 4 méthodes + score combiné (Phase 4)
  5. Classement comparatif affiché en tableau et sauvegardé en CSV

Usage :
    python scripts/demo_phase4.py
    python scripts/demo_phase4.py --offre data/offres/offre_data_engineer.txt
    python scripts/demo_phase4.py --methode tfidf
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))

from config import DOSSIER_CVS, DOSSIER_OFFRES, DOSSIER_RESULTATS, LOG_DATE_FORMAT, LOG_FORMAT, LOG_NIVEAU
from src.extraction.pdf_reader import extraire_texte
from src.matching.pipeline import charger_offre_txt, scorer_candidat
from src.nlp_ner.parser import extraire_entites
from src.normalisation.calcul_experience import calculer_experience_mois, periodes_depuis_experiences
from src.normalisation.normaliseur import normaliser_competences, normaliser_nom, normaliser_postes

logging.basicConfig(level=LOG_NIVEAU, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
logger = logging.getLogger(__name__)

DOSSIER_SORTIE = DOSSIER_RESULTATS / "phase4"


def pipeline_cv(chemin_cv: Path):
    """Exécute le pipeline P1→P2→P3 sur un CV et retourne le profil normalisé.

    Args:
        chemin_cv: Chemin vers le PDF.

    Returns:
        Tuple (profil_cv, exp_mois) ou (None, 0) en cas d'erreur.
    """
    try:
        texte  = extraire_texte(chemin_cv)
        profil = extraire_entites(texte, source_fichier=chemin_cv.name)
        # Normalisation
        profil.nom         = normaliser_nom(profil.nom)
        profil.competences = normaliser_competences(profil.competences)
        periodes  = periodes_depuis_experiences(profil.experiences)
        exp_mois  = calculer_experience_mois(periodes)
        return profil, exp_mois
    except Exception as exc:
        logger.error("Erreur pipeline sur %s : %s", chemin_cv.name, exc)
        return None, 0


def main(chemins_cv: list[Path], chemin_offre: Path, methode: str) -> None:
    """Point d'entrée principal.

    Args:
        chemins_cv: Liste des CV PDF à scorer.
        chemin_offre: Chemin vers le fichier texte de l'offre.
        methode: Méthode de scoring à afficher en priorité.
    """
    if not chemins_cv:
        print("Aucun CV trouvé."); sys.exit(0)

    if not chemin_offre.exists():
        print(f"Offre introuvable : {chemin_offre}"); sys.exit(1)

    print(f"\n{'='*75}")
    print(f"  PHASE 4 — Matching candidat-offre")
    print(f"  Offre : {chemin_offre.name}")
    print(f"  CV    : {len(chemins_cv)} candidats")
    print(f"{'='*75}\n")

    # Chargement de l'offre
    offre = charger_offre_txt(chemin_offre)
    print(f"Offre chargée : « {offre.titre} »")
    print(f"  Compétences requises : {', '.join(offre.competences_requises)}")
    print(f"  Knock-out            : {', '.join(offre.competences_knockout)}")
    print(f"  Expérience           : {offre.exp_min_mois}–{offre.exp_max_mois} mois")
    print(f"  Formation min        : bac+{offre.niveau_formation_min}\n")

    # Scoring de chaque CV
    lignes: list[dict] = []
    debut_total = time.perf_counter()

    for chemin_cv in chemins_cv:
        debut = time.perf_counter()
        profil, exp_mois = pipeline_cv(chemin_cv)
        if profil is None:
            continue

        scores = scorer_candidat(profil, offre, methode="combined", exp_cv_mois=exp_mois)
        scores["duree_ms"] = round((time.perf_counter() - debut) * 1000, 1)
        lignes.append(scores)

    duree_totale = (time.perf_counter() - debut_total) * 1000

    if not lignes:
        print("Aucun candidat scoré."); sys.exit(1)

    # Tri par score combiné décroissant
    df = pd.DataFrame(lignes).sort_values("score_combined", ascending=False).reset_index(drop=True)
    df.index += 1  # rang commence à 1

    # ── Affichage terminal ────────────────────────────────────────────────────
    colonnes_affichage = ["nom", "score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined", "knock_out", "exp_mois"]
    df_affich = df[colonnes_affichage].copy()
    df_affich.columns = ["Candidat", "Règles", "TF-IDF", "BM25", "SBERT", "Combiné", "KO", "Exp(mois)"]

    print(df_affich.to_string(index=True))
    print(f"\n  Durée totale : {duree_totale:.0f} ms\n")

    # ── Sauvegarde CSV ────────────────────────────────────────────────────────
    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    nom_offre = chemin_offre.stem
    chemin_csv = DOSSIER_SORTIE / f"classement_{nom_offre}.csv"
    df.to_csv(chemin_csv, index=True, encoding="utf-8-sig")
    print(f"  Classement sauvegardé : {chemin_csv}\n")

    # ── Analyse comparative des méthodes ─────────────────────────────────────
    print("─── Corrélations entre méthodes (Spearman) ───")
    methodes = ["score_regles", "score_tfidf", "score_bm25", "score_sbert"]
    corr = df[methodes].corr(method="spearman").round(2)
    print(corr.to_string())
    print()

    # Sauvegarde de la matrice de corrélation
    chemin_corr = DOSSIER_SORTIE / f"correlations_{nom_offre}.csv"
    corr.to_csv(chemin_corr, encoding="utf-8-sig")
    print(f"  Corrélations sauvegardées : {chemin_corr}")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Démonstration Phase 4 — Matching")
    parser.add_argument("--offre",   type=Path, default=DOSSIER_OFFRES / "offre_data_engineer.txt")
    parser.add_argument("--methode", type=str,  default="combined",
                        choices=["regles", "tfidf", "bm25", "sbert", "combined"])
    parser.add_argument("--cv",      type=Path, nargs="*")
    args = parser.parse_args()

    liste_cv = args.cv if args.cv else sorted(DOSSIER_CVS.glob("*.pdf"))
    main(liste_cv, args.offre, args.methode)
