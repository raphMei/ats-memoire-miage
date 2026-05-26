"""
Script de démonstration — Phase 1 : Extraction de texte depuis PDF.

Exécute l'extraction sur tous les CV présents dans data/cvs/ et écrit
les textes extraits dans resultats/phase1/<nom_cv>.txt.

Usage :
    python scripts/demo_phase1.py
    python scripts/demo_phase1.py --cv data/cvs/CV1_Carlos_Garcia.pdf
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Ajout du répertoire racine au path
sys.path.insert(0, str(Path(__file__).parents[1]))

from config import DOSSIER_CVS, DOSSIER_RESULTATS, LOG_DATE_FORMAT, LOG_FORMAT, LOG_NIVEAU
from src.extraction.pdf_reader import ErreurExtraction, extraire_texte

# ── Configuration du logging ──────────────────────────────────────────────────
logging.basicConfig(level=LOG_NIVEAU, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
logger = logging.getLogger(__name__)

DOSSIER_SORTIE = DOSSIER_RESULTATS / "phase1"


def traiter_cv(chemin_cv: Path, dossier_sortie: Path) -> dict:
    """Extrait le texte d'un CV et l'écrit dans un fichier .txt.

    Args:
        chemin_cv: Chemin vers le fichier PDF.
        dossier_sortie: Dossier où écrire le résultat.

    Returns:
        Dictionnaire avec les métriques : nom, chars, durée, succès.
    """
    debut = time.perf_counter()
    resultat = {
        "nom": chemin_cv.name,
        "chars": 0,
        "duree_ms": 0,
        "succes": False,
        "erreur": None,
    }

    try:
        texte = extraire_texte(chemin_cv)
        duree_ms = (time.perf_counter() - debut) * 1000

        # Écriture du texte extrait
        dossier_sortie.mkdir(parents=True, exist_ok=True)
        fichier_sortie = dossier_sortie / (chemin_cv.stem + ".txt")
        fichier_sortie.write_text(texte, encoding="utf-8")

        resultat["chars"] = len(texte)
        resultat["duree_ms"] = round(duree_ms, 1)
        resultat["succes"] = True

        print(f"  ✔ {chemin_cv.name:<45} {len(texte):>6} chars  {duree_ms:>7.1f} ms")

    except (FileNotFoundError, ErreurExtraction) as exc:
        duree_ms = (time.perf_counter() - debut) * 1000
        resultat["duree_ms"] = round(duree_ms, 1)
        resultat["erreur"] = str(exc)
        print(f"  ✘ {chemin_cv.name:<45} ERREUR : {exc}")

    return resultat


def main(chemins_cv: list[Path]) -> None:
    """Point d'entrée principal du script de démonstration.

    Args:
        chemins_cv: Liste des PDF à traiter.
    """
    if not chemins_cv:
        print(f"Aucun PDF trouvé dans {DOSSIER_CVS}")
        print("Déposez vos CV fictifs dans data/cvs/ et relancez le script.")
        sys.exit(0)

    print(f"\n{'='*65}")
    print(f"  PHASE 1 — Extraction de texte ({len(chemins_cv)} CV)")
    print(f"  Sortie : {DOSSIER_SORTIE.relative_to(Path.cwd()) if DOSSIER_SORTIE.is_relative_to(Path.cwd()) else DOSSIER_SORTIE}")
    print(f"{'='*65}")

    resultats = [traiter_cv(cv, DOSSIER_SORTIE) for cv in chemins_cv]

    # ── Récapitulatif ──────────────────────────────────────────────────────────
    nb_succes = sum(1 for r in resultats if r["succes"])
    nb_echecs = len(resultats) - nb_succes
    total_chars = sum(r["chars"] for r in resultats)
    duree_totale = sum(r["duree_ms"] for r in resultats)

    print(f"\n{'─'*65}")
    print(f"  Résultat : {nb_succes}/{len(resultats)} extractions réussies")
    print(f"  Total    : {total_chars} caractères extraits en {duree_totale:.1f} ms")
    if nb_echecs:
        print(f"  Échecs   : {nb_echecs} fichier(s) en erreur")
    print(f"{'='*65}\n")

    # Aperçu des 300 premiers caractères du premier CV réussi
    premier_succes = next((r for r in resultats if r["succes"]), None)
    if premier_succes:
        fichier_apercu = DOSSIER_SORTIE / (Path(premier_succes["nom"]).stem + ".txt")
        if fichier_apercu.exists():
            apercu = fichier_apercu.read_text(encoding="utf-8")[:300]
            print(f"Aperçu — {premier_succes['nom']} :\n")
            print(apercu)
            print("\n[...]\n")

    sys.exit(0 if nb_echecs == 0 else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Démonstration Phase 1 — Extraction PDF")
    parser.add_argument(
        "--cv",
        type=Path,
        nargs="*",
        help="Chemin(s) vers des PDF spécifiques (défaut : tous dans data/cvs/)",
    )
    args = parser.parse_args()

    if args.cv:
        liste_cv = args.cv
    else:
        liste_cv = sorted(DOSSIER_CVS.glob("*.pdf"))

    main(liste_cv)
