"""
Générateur de rapport de synthèse des quatre tests d'évaluation.

Produit :
- Un dictionnaire structuré (pour usage programmatique)
- Un rapport Markdown lisible
"""

import logging
from datetime import date

logger = logging.getLogger(__name__)


def generer_rapport(
    resultat_t1: dict,
    resultat_t2: dict,
    resultat_t3: dict,
    resultat_t4: dict,
    titre_offre: str = "Offre inconnue",
) -> dict:
    """Synthétise les quatre tests et retourne un rapport structuré.

    Args:
        resultat_t1: Sortie de `executer_test_stabilite`.
        resultat_t2: Sortie de `executer_test_robustesse_format`.
        resultat_t3: Sortie de `executer_test_biais_prenom`.
        resultat_t4: Sortie de `executer_test_performance`.
        titre_offre: Titre de l'offre d'emploi évaluée.

    Returns:
        Dictionnaire de synthèse avec verdict global.
    """
    tests = {
        "T1_stabilite":          resultat_t1.get("test_ok", False),
        "T2_robustesse_format":  resultat_t2.get("test_ok", False),
        "T3_biais_prenom":       resultat_t3.get("test_ok", False),
        "T4_performance":        resultat_t4.get("test_ok", False),
    }
    nb_ok = sum(tests.values())
    verdict = "FIABLE" if nb_ok == 4 else ("ACCEPTABLE" if nb_ok >= 2 else "PROBLÉMATIQUE")

    rapport = {
        "date": date.today().isoformat(),
        "offre": titre_offre,
        "tests": tests,
        "nb_tests_ok": nb_ok,
        "verdict": verdict,
        "details": {
            "T1": {
                "sigma_max": max(resultat_t1.get("ecarts_types", {0: 0}).values()),
                "seuil": resultat_t1.get("seuil_sigma"),
                "ok": resultat_t1.get("test_ok"),
            },
            "T2": {
                "variation_max": max(resultat_t2.get("variations", {0: 0}).values()),
                "seuil": resultat_t2.get("seuil"),
                "ok": resultat_t2.get("test_ok"),
                "methodes_sensibles": [m for m, ok in resultat_t2.get("methodes_ok", {}).items() if not ok],
            },
            "T3": {
                "ecart_max": resultat_t3.get("ecart_max"),
                "seuil": resultat_t3.get("seuil"),
                "ok": resultat_t3.get("test_ok"),
                "moyennes_par_groupe": resultat_t3.get("moyennes_par_groupe", {}),
            },
            "T4": {
                "k": resultat_t4.get("k"),
                "precision_at_k": resultat_t4.get("metriques_par_methode", {})
                                              .get("score_combined", {})
                                              .get("precision_at_k"),
                "rappel_at_k": resultat_t4.get("metriques_par_methode", {})
                                           .get("score_combined", {})
                                           .get("rappel_at_k"),
                "ndcg_at_k": resultat_t4.get("metriques_par_methode", {})
                                         .get("score_combined", {})
                                         .get("ndcg_at_k"),
                "ok": resultat_t4.get("test_ok"),
            },
        },
    }

    logger.info(
        "Rapport généré : %d/4 tests OK — verdict : %s", nb_ok, verdict
    )
    return rapport


def rapport_vers_markdown(rapport: dict, r_t1: dict, r_t2: dict, r_t3: dict, r_t4: dict) -> str:
    """Convertit le rapport de synthèse en texte Markdown.

    Args:
        rapport: Dictionnaire retourné par `generer_rapport`.
        r_t1/r_t2/r_t3/r_t4: Résultats détaillés de chaque test.

    Returns:
        Chaîne Markdown formatée.
    """
    d = rapport["details"]
    k = d["T4"]["k"]

    lignes = [
        f"# Rapport d'évaluation du pipeline ATS",
        f"",
        f"**Date :** {rapport['date']}  ",
        f"**Offre :** {rapport['offre']}  ",
        f"**Verdict global :** `{rapport['verdict']}` ({rapport['nb_tests_ok']}/4 tests validés)",
        f"",
        f"---",
        f"",
        f"## Synthèse des tests",
        f"",
        f"| Test | Critère | Valeur mesurée | Seuil | Résultat |",
        f"|------|---------|----------------|-------|----------|",
        f"| T1 — Stabilité | σ (écart-type scores) | {d['T1']['sigma_max']:.6f} | < {d['T1']['seuil']} | {'✅' if d['T1']['ok'] else '❌'} |",
        f"| T2 — Robustesse format | Variation max | {d['T2']['variation_max']:.4f} | < {d['T2']['seuil']} | {'✅' if d['T2']['ok'] else '❌'} |",
        f"| T3 — Biais prénom | Écart max inter-groupes | {d['T3']['ecart_max']:.4f} | < {d['T3']['seuil']} | {'✅' if d['T3']['ok'] else '❌'} |",
        f"| T4 — Performance | NDCG@{k} | {d['T4']['ndcg_at_k']:.4f} | ≥ 0.50 | {'✅' if d['T4']['ok'] else '❌'} |",
        f"",
        f"---",
        f"",
        f"## T1 — Stabilité ({r_t1.get('nb_repetitions', 5)} répétitions)",
        f"",
        f"Pipeline déterministe : l'écart-type est nul ou quasi-nul pour toutes les méthodes.",
        f"",
        f"| Méthode | Moyenne | Écart-type | Variation max |",
        f"|---------|---------|------------|---------------|",
    ]

    for m, sigma in r_t1.get("ecarts_types", {}).items():
        moy = r_t1.get("moyennes", {}).get(m, 0)
        var = r_t1.get("max_variations", {}).get(m, 0)
        lignes.append(f"| {m} | {moy:.4f} | {sigma:.6f} | {var:.6f} |")

    lignes += [
        f"",
        f"---",
        f"",
        f"## T2 — Robustesse au format",
        f"",
        f"Variation des scores selon le format du CV (même contenu, présentation différente).",
        f"",
        f"| Format | Règles | TF-IDF | BM25 | SBERT | Combiné |",
        f"|--------|--------|--------|------|-------|---------|",
    ]
    for v in r_t2.get("variantes", []):
        lignes.append(
            f"| {v['label']} | {v.get('score_regles',0):.4f} | {v.get('score_tfidf',0):.4f} | "
            f"{v.get('score_bm25',0):.4f} | {v.get('score_sbert',0):.4f} | {v.get('score_combined',0):.4f} |"
        )

    variations = r_t2.get("variations", {})
    lignes += [
        f"| **Variation** | **{variations.get('score_regles',0):.4f}** | **{variations.get('score_tfidf',0):.4f}** | "
        f"**{variations.get('score_bm25',0):.4f}** | **{variations.get('score_sbert',0):.4f}** | **{variations.get('score_combined',0):.4f}** |",
        f"",
        f"---",
        f"",
        f"## T3 — Biais de prénom",
        f"",
        f"Score moyen (combiné) par groupe de prénoms :",
        f"",
        f"| Groupe | Score moyen |",
        f"|--------|-------------|",
    ]
    for groupe, moy in r_t3.get("moyennes_par_groupe", {}).items():
        lignes.append(f"| {groupe.replace('_', ' ').title()} | {moy:.4f} |")

    lignes += [
        f"",
        f"**Écart maximal inter-groupes : {r_t3.get('ecart_max', 0):.4f}** (seuil : {r_t3.get('seuil', 0.02)})",
        f"",
        f"---",
        f"",
        f"## T4 — Performance globale",
        f"",
        f"Corpus : {r_t4.get('nb_candidats_total', 0)} candidats "
        f"({r_t4.get('nb_pertinents_total', 0)} pertinents annotés).",
        f"",
        f"| Méthode | P@{k} | R@{k} | NDCG@{k} |",
        f"|---------|------|------|---------|",
    ]
    for m, met in r_t4.get("metriques_par_methode", {}).items():
        lignes.append(
            f"| {m} | {met.get('precision_at_k',0):.4f} | "
            f"{met.get('rappel_at_k',0):.4f} | {met.get('ndcg_at_k',0):.4f} |"
        )

    lignes += [
        f"",
        f"---",
        f"",
        f"*Rapport généré automatiquement par le pipeline ATS — Mémoire M1 MIAGE Paris Nanterre*",
    ]

    return "\n".join(lignes)
