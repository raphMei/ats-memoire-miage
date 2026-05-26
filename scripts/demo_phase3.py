"""
Script de démonstration — Phase 3 : Normalisation des données.

Chaîne complète Phase 1 → Phase 2 → Phase 3 :
  1. Extraction texte (Phase 1)
  2. Extraction d'entités NER (Phase 2)
  3. Normalisation : compétences, postes, nom, calcul d'expérience (Phase 3)
  4. Sauvegarde des profils normalisés en JSON dans resultats/phase3/
  5. Affichage comparatif brut vs normalisé dans le terminal

Usage :
    python scripts/demo_phase3.py
    python scripts/demo_phase3.py --cv data/cvs/CV1_Carlos_Garcia_DataEngineer.pdf
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from config import DOSSIER_CVS, DOSSIER_RESULTATS, LOG_DATE_FORMAT, LOG_FORMAT, LOG_NIVEAU
from src.extraction.pdf_reader import extraire_texte
from src.nlp_ner.parser import extraire_entites
from src.normalisation.calcul_experience import (
    calculer_experience_mois,
    periodes_depuis_experiences,
)
from src.normalisation.normaliseur import (
    normaliser_competences,
    normaliser_nom,
    normaliser_postes,
)

logging.basicConfig(level=LOG_NIVEAU, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
logger = logging.getLogger(__name__)

DOSSIER_SORTIE = DOSSIER_RESULTATS / "phase3"


def normaliser_profil(profil) -> dict:
    """Applique toutes les normalisations sur un ProfilCandidat.

    Args:
        profil: ProfilCandidat brut issu de la Phase 2.

    Returns:
        Dictionnaire avec les données normalisées.
    """
    # Normalisation du nom (suppression du titre de poste collé)
    nom_normalise = normaliser_nom(profil.nom)

    # Normalisation des compétences (synonymes + déduplication)
    comps_normalisees = normaliser_competences(profil.competences)

    # Normalisation des intitulés de postes dans les expériences
    experiences_normalisees = []
    for exp in profil.experiences:
        experiences_normalisees.append({
            "titre_poste_brut": exp.titre_poste,
            "titre_poste_normalise": normaliser_postes(exp.titre_poste),
            "entreprise": exp.entreprise,
            "lieu": exp.lieu,
            "date_debut": exp.date_debut.isoformat() if exp.date_debut else None,
            "date_fin": exp.date_fin.isoformat() if exp.date_fin else None,
            "en_cours": exp.en_cours,
        })

    # Calcul de l'expérience totale avec fusion d'intervalles
    periodes = periodes_depuis_experiences(profil.experiences)
    exp_totale_mois = calculer_experience_mois(periodes)
    exp_totale_brute_mois = profil.experience_totale_mois()

    return {
        "source_fichier": profil.source_fichier,
        "nom_brut": profil.nom,
        "nom_normalise": nom_normalise,
        "email": profil.email,
        "telephone": profil.telephone,
        "lieu": profil.lieu,
        "competences_brutes": profil.competences,
        "competences_normalisees": comps_normalisees,
        "nb_competences_avant": len(profil.competences),
        "nb_competences_apres": len(comps_normalisees),
        "experiences": experiences_normalisees,
        "experience_totale_mois_brute": exp_totale_brute_mois,
        "experience_totale_mois_fusion": exp_totale_mois,
        "formations": [
            {
                "intitule": f.intitule,
                "etablissement": f.etablissement,
                "annee_fin": f.annee_fin,
            }
            for f in profil.formations
        ],
        "langues": profil.langues,
    }


def traiter_cv(chemin_cv: Path) -> dict:
    """Pipeline complet Phase 1 → 2 → 3 pour un CV.

    Args:
        chemin_cv: Chemin vers le fichier PDF.

    Returns:
        Métriques et données normalisées.
    """
    debut = time.perf_counter()
    try:
        # Phase 1 : extraction
        texte = extraire_texte(chemin_cv)
        # Phase 2 : NER
        profil = extraire_entites(texte, source_fichier=chemin_cv.name)
        # Phase 3 : normalisation
        donnees_norm = normaliser_profil(profil)

        # Sauvegarde
        DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
        fichier_json = DOSSIER_SORTIE / (chemin_cv.stem + "_normalise.json")
        fichier_json.write_text(
            json.dumps(donnees_norm, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        duree_ms = (time.perf_counter() - debut) * 1000
        return {**donnees_norm, "succes": True, "duree_ms": round(duree_ms, 1)}

    except Exception as exc:
        logger.error("Erreur sur %s : %s", chemin_cv.name, exc)
        return {
            "source_fichier": chemin_cv.name,
            "succes": False,
            "duree_ms": round((time.perf_counter() - debut) * 1000, 1),
        }


def afficher_tableau(resultats: list[dict]) -> None:
    """Affiche le résumé tabulaire comparatif brut vs normalisé.

    Args:
        resultats: Liste des dictionnaires retournés par `traiter_cv`.
    """
    print(f"\n{'='*90}")
    print(f"  PHASE 3 — Normalisation ({len(resultats)} CV)")
    print(f"{'='*90}")
    entete = (
        f"  {'CV':<40} {'Nom normalisé':<22} "
        f"{'Comp':>4} {'→':>2} {'Comp':>4}  "
        f"{'Exp brute':>9} {'Exp fusion':>10}"
    )
    print(entete)
    print(f"  {'Brut':>58} {'(mois)':>9} {'(mois)':>10}")
    print(f"  {'─'*86}")

    for r in resultats:
        if not r.get("succes"):
            print(f"  ✘ {r['source_fichier']}")
            continue
        nom = r.get("nom_normalise", "—")[:20]
        fich = r["source_fichier"][:38]
        av = r.get("nb_competences_avant", 0)
        ap = r.get("nb_competences_apres", 0)
        brute = r.get("experience_totale_mois_brute", 0)
        fusion = r.get("experience_totale_mois_fusion", 0)
        print(
            f"  ✔ {fich:<39} {nom:<22} "
            f"{av:>4} {'→':>2} {ap:>4}  "
            f"{brute:>9} {fusion:>10}"
        )

    nb_ok = sum(1 for r in resultats if r.get("succes"))
    duree = sum(r.get("duree_ms", 0) for r in resultats)
    print(f"  {'─'*86}")
    print(f"  {nb_ok}/{len(resultats)} CV traités — {duree:.1f} ms total")
    print(f"  Sortie : {DOSSIER_SORTIE}")
    print(f"{'='*90}\n")


def afficher_detail(donnees: dict) -> None:
    """Affiche le détail normalisé d'un profil dans le terminal.

    Args:
        donnees: Dictionnaire normalisé produit par `normaliser_profil`.
    """
    print(f"─── Détail normalisé : {donnees.get('source_fichier', '?')} ───")
    print(f"  Nom brut       : {donnees.get('nom_brut', '—')}")
    print(f"  Nom normalisé  : {donnees.get('nom_normalise', '—')}")
    print(f"  Email          : {donnees.get('email', '—')}")
    print(f"  Lieu           : {donnees.get('lieu', '—')}")

    comps = donnees.get("competences_normalisees", [])
    print(f"  Compétences    : {', '.join(comps[:12])}{'…' if len(comps) > 12 else ''}")
    print(f"  Langues        : {donnees.get('langues', {})}")

    exp_b = donnees.get("experience_totale_mois_brute", 0)
    exp_f = donnees.get("experience_totale_mois_fusion", 0)
    print(f"  Expérience     : {exp_b} mois bruts → {exp_f} mois après fusion ({exp_b - exp_f} mois dédupliqués)")

    print("  Expériences :")
    for e in donnees.get("experiences", []):
        debut = e.get("date_debut", "?")
        fin = "Aujourd'hui" if e.get("en_cours") else e.get("date_fin", "?")
        brut = e.get("titre_poste_brut", "?")
        norm = e.get("titre_poste_normalise", "?")
        signe = " → " + norm if norm != brut.lower() else ""
        print(f"    • [{debut} → {fin}]  {brut}{signe}  @  {e.get('entreprise', '?')}")
    print()


def main(chemins_cv: list[Path]) -> None:
    """Point d'entrée principal.

    Args:
        chemins_cv: Liste des fichiers PDF à traiter.
    """
    if not chemins_cv:
        print(f"Aucun PDF trouvé dans {DOSSIER_CVS}")
        sys.exit(0)

    resultats = [traiter_cv(cv) for cv in chemins_cv]
    afficher_tableau(resultats)

    # Détail du premier CV réussi
    premier = next((r for r in resultats if r.get("succes")), None)
    if premier:
        afficher_detail(premier)

    nb_echecs = sum(1 for r in resultats if not r.get("succes"))
    sys.exit(0 if nb_echecs == 0 else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Démonstration Phase 3 — Normalisation")
    parser.add_argument(
        "--cv",
        type=Path,
        nargs="*",
        help="Chemin(s) vers des PDF spécifiques (défaut : tous dans data/cvs/)",
    )
    args = parser.parse_args()
    liste_cv = args.cv if args.cv else sorted(DOSSIER_CVS.glob("*.pdf"))
    main(liste_cv)
