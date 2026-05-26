"""
Script de démonstration — Phase 2 : Traitement linguistique et NER.

Chaîne Phase 1 → Phase 2 :
  1. Lit les textes extraits dans resultats/phase1/
  2. Exécute le parser NER sur chacun
  3. Sérialise les ProfilCandidat en JSON dans resultats/phase2/
  4. Affiche un résumé tabulaire dans le terminal

Usage :
    python scripts/demo_phase2.py
    python scripts/demo_phase2.py --txt resultats/phase1/CV1_Carlos_Garcia_DataEngineer.txt
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from config import DOSSIER_RESULTATS, LOG_DATE_FORMAT, LOG_FORMAT, LOG_NIVEAU
from src.nlp_ner.parser import extraire_entites

logging.basicConfig(level=LOG_NIVEAU, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
logger = logging.getLogger(__name__)

DOSSIER_ENTREE = DOSSIER_RESULTATS / "phase1"
DOSSIER_SORTIE = DOSSIER_RESULTATS / "phase2"


def traiter_fichier(chemin_txt: Path) -> dict:
    """Parse un fichier texte Phase 1 et écrit le JSON Phase 2.

    Args:
        chemin_txt: Chemin vers le fichier .txt extrait en Phase 1.

    Returns:
        Métriques de traitement.
    """
    debut = time.perf_counter()
    metriques = {
        "fichier": chemin_txt.name,
        "succes": False,
        "nom": "",
        "email": "",
        "competences": 0,
        "experiences": 0,
        "formations": 0,
        "langues": 0,
        "duree_ms": 0,
    }

    try:
        texte = chemin_txt.read_text(encoding="utf-8")
        profil = extraire_entites(texte, source_fichier=chemin_txt.name)

        # Sauvegarde JSON
        DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
        fichier_json = DOSSIER_SORTIE / (chemin_txt.stem + ".json")
        fichier_json.write_text(profil.to_json(), encoding="utf-8")

        duree_ms = (time.perf_counter() - debut) * 1000
        metriques.update(
            {
                "succes": True,
                "nom": profil.nom,
                "email": profil.email,
                "competences": len(profil.competences),
                "experiences": len(profil.experiences),
                "formations": len(profil.formations),
                "langues": len(profil.langues),
                "duree_ms": round(duree_ms, 1),
            }
        )

    except Exception as exc:
        metriques["duree_ms"] = round((time.perf_counter() - debut) * 1000, 1)
        logger.error("Erreur sur %s : %s", chemin_txt.name, exc)

    return metriques


def afficher_resume(resultats: list[dict]) -> None:
    """Affiche un résumé tabulaire dans le terminal.

    Args:
        resultats: Liste des métriques retournées par `traiter_fichier`.
    """
    print(f"\n{'='*80}")
    print(f"  PHASE 2 — NER / Extraction d'entités ({len(resultats)} CV)")
    print(f"{'='*80}")
    entete = f"  {'Fichier':<40} {'Nom':<22} {'Comp':>4} {'Exp':>3} {'Form':>4} {'Lang':>4} {'ms':>6}"
    print(entete)
    print(f"  {'─'*76}")

    for r in resultats:
        statut = "✔" if r["succes"] else "✘"
        nom_court = r["nom"][:20] if r["nom"] else "(non détecté)"
        fich_court = r["fichier"][:38]
        print(
            f"  {statut} {fich_court:<39} {nom_court:<22} "
            f"{r['competences']:>4} {r['experiences']:>3} {r['formations']:>4} "
            f"{r['langues']:>4} {r['duree_ms']:>6.1f}"
        )

    nb_succes = sum(1 for r in resultats if r["succes"])
    duree_totale = sum(r["duree_ms"] for r in resultats)
    print(f"  {'─'*76}")
    print(f"  Résultat : {nb_succes}/{len(resultats)} succès  |  {duree_totale:.1f} ms total")
    print(f"  Sortie   : {DOSSIER_SORTIE}")
    print(f"{'='*80}\n")


def afficher_profil_detaille(chemin_json: Path) -> None:
    """Affiche le détail structuré d'un profil JSON.

    Args:
        chemin_json: Chemin vers le fichier JSON produit.
    """
    if not chemin_json.exists():
        return
    data = json.loads(chemin_json.read_text(encoding="utf-8"))
    print(f"─── Détail : {chemin_json.name} ───")
    print(f"  Nom         : {data.get('nom', '—')}")
    print(f"  Email       : {data.get('email', '—')}")
    print(f"  Téléphone   : {data.get('telephone', '—')}")
    print(f"  Lieu        : {data.get('lieu', '—')}")
    print(f"  Compétences : {', '.join(data.get('competences', [])[:10])}{'…' if len(data.get('competences', [])) > 10 else ''}")
    print(f"  Langues     : {data.get('langues', {})}")
    print("  Expériences :")
    for e in data.get("experiences", []):
        debut = e.get("date_debut", "?")
        fin = "Aujourd'hui" if e.get("en_cours") else e.get("date_fin", "?")
        print(f"    • {e.get('titre_poste', '?')} @ {e.get('entreprise', '?')} ({debut} → {fin})")
    print("  Formations :")
    for f in data.get("formations", []):
        print(f"    • {f.get('intitule', '?')} — {f.get('etablissement', '?')} ({f.get('annee_fin', '?')})")
    print()


def main(chemins_txt: list[Path]) -> None:
    """Point d'entrée principal.

    Args:
        chemins_txt: Liste des fichiers .txt Phase 1 à traiter.
    """
    if not chemins_txt:
        print(f"Aucun fichier .txt trouvé dans {DOSSIER_ENTREE}")
        print("Lancez d'abord scripts/demo_phase1.py pour générer les textes extraits.")
        sys.exit(0)

    resultats = [traiter_fichier(f) for f in chemins_txt]
    afficher_resume(resultats)

    # Affichage du détail du premier CV réussi
    premier = next((r for r in resultats if r["succes"]), None)
    if premier:
        chemin_json = DOSSIER_SORTIE / (Path(premier["fichier"]).stem + ".json")
        afficher_profil_detaille(chemin_json)

    nb_echecs = sum(1 for r in resultats if not r["succes"])
    sys.exit(0 if nb_echecs == 0 else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Démonstration Phase 2 — NER")
    parser.add_argument(
        "--txt",
        type=Path,
        nargs="*",
        help="Fichier(s) .txt Phase 1 spécifiques (défaut : tous dans resultats/phase1/)",
    )
    args = parser.parse_args()

    if args.txt:
        liste_txt = args.txt
    else:
        liste_txt = sorted(DOSSIER_ENTREE.glob("*.txt"))

    main(liste_txt)
