"""
Application Streamlit — Démo interactive du Pipeline ATS.

Visualise les 5 phases du pipeline pas à pas avec explications pédagogiques.

Lancement :
    cd ats_pipeline
    streamlit run app.py
"""

import logging
import sys
import tempfile
import time
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# ─── Chemin racine ────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import (
    DOSSIER_CVS,
    DOSSIER_OFFRES,
    T1_NB_REPETITIONS,
    T1_SEUIL_SIGMA,
    T2_SEUIL_VARIATION,
    T3_SEUIL_ECART,
    T4_K,
)
from src.extraction.pdf_reader import ErreurExtraction, extraire_texte
from src.matching.pipeline import charger_offre_txt, scorer_candidat
from src.matching.regles import OffreEmploi, scorer_regles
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
from src.evaluation.rapport import generer_rapport, rapport_vers_markdown
from src.evaluation.test_biais_prenom import executer_test_biais_prenom
from src.evaluation.test_performance import (
    ANNOTATIONS_CV_FICTIFS,
    PROFILS_SYNTHETIQUES,
    executer_test_performance,
)
from src.evaluation.test_robustesse_format import executer_test_robustesse_format
from src.evaluation.test_stabilite import executer_test_stabilite

logging.basicConfig(level=logging.WARNING)

# ─── Configuration de la page ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Pipeline ATS — Démo",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Pipeline ATS — Mémoire M1 MIAGE Paris Nanterre",
    },
)

# ─── CSS personnalisé ─────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* En-tête de phase */
.phase-header {
    background: linear-gradient(135deg, #1a3a5c 0%, #2563a8 100%);
    color: white; padding: 1.2rem 1.5rem;
    border-radius: 10px; margin-bottom: 1.2rem;
}
.phase-number { font-size: 0.75rem; opacity: 0.7;
    text-transform: uppercase; letter-spacing: 2px; }
.phase-title  { font-size: 1.5rem; font-weight: 700; margin: 0.2rem 0 0; }
.phase-sub    { font-size: 0.9rem; opacity: 0.85; margin-top: 0.2rem; }

/* Boîte d'explication */
.explain {
    background: #f0f7ff; border-left: 4px solid #2563a8;
    padding: 0.9rem 1.1rem; border-radius: 0 8px 8px 0; margin: 0.8rem 0 1.2rem;
    font-size: 0.93rem; line-height: 1.5;
}
.explain b { color: #1a3a5c; }

/* Tags compétences / langues */
.tag-comp {
    display: inline-block; background: #dbeafe; color: #1e40af;
    padding: 0.15rem 0.55rem; border-radius: 12px;
    margin: 0.15rem; font-size: 0.82rem; font-weight: 500;
}
.tag-lang {
    display: inline-block; background: #dcfce7; color: #166534;
    padding: 0.15rem 0.55rem; border-radius: 12px;
    margin: 0.15rem; font-size: 0.82rem;
}
.tag-missing {
    display: inline-block; background: #fee2e2; color: #991b1b;
    padding: 0.15rem 0.55rem; border-radius: 12px;
    margin: 0.15rem; font-size: 0.82rem;
}

/* Badges verdict */
.badge { display: inline-block; padding: 0.35rem 1rem;
    border-radius: 20px; font-weight: 700; font-size: 1rem; }
.badge-ok   { background:#d1fae5; color:#065f46; }
.badge-ko   { background:#fee2e2; color:#991b1b; }
.badge-fiable       { background:#d1fae5; color:#065f46;  font-size:1.2rem; }
.badge-acceptable   { background:#fef3c7; color:#92400e;  font-size:1.2rem; }
.badge-problematique{ background:#fee2e2; color:#991b1b;  font-size:1.2rem; }

/* Score bar maison */
.score-bar-bg { background:#e5e7eb; border-radius:6px; height:10px; }
.score-bar-fg { background:#2563a8; border-radius:6px; height:10px; }

/* Info tech (expandeur) */
.tech-note { color: #6b7280; font-size: 0.85rem; font-style: italic; }
</style>
""",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS — Fonctions utilitaires
# ══════════════════════════════════════════════════════════════════════════════

def _charger_offre_depuis_texte(texte: str) -> OffreEmploi:
    """Écrit le texte dans un fichier temporaire et charge l'OffreEmploi.

    Args:
        texte: Texte brut de l'offre d'emploi.

    Returns:
        OffreEmploi parsée.
    """
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".txt", delete=False
    ) as f:
        f.write(texte)
        chemin_tmp = Path(f.name)
    try:
        return charger_offre_txt(chemin_tmp)
    finally:
        chemin_tmp.unlink(missing_ok=True)


def _faire_scorer(offre: OffreEmploi):
    """Retourne un callable (texte_cv, offre) → scores pour les tests Phase 5.

    Args:
        offre: OffreEmploi pré-chargée.

    Returns:
        Callable compatible avec les tests T1/T2/T3.
    """
    def _scorer(texte_cv: str, _offre) -> dict:
        profil = extraire_entites(texte_cv)
        profil.competences = normaliser_competences(profil.competences)
        profil.nom = normaliser_nom(profil.nom)
        periodes = periodes_depuis_experiences(profil.experiences)
        exp_mois = calculer_experience_mois(periodes)
        return scorer_candidat(profil, offre, exp_cv_mois=exp_mois)
    return _scorer


@st.cache_data(show_spinner=False)
def _run_pipeline(pdf_bytes: bytes, offre_texte: str) -> dict:
    """Exécute le pipeline complet P1→P5 sur le PDF fourni.

    Mis en cache par Streamlit pour éviter de recalculer à chaque interaction.

    Args:
        pdf_bytes: Contenu binaire du PDF.
        offre_texte: Texte brut de l'offre d'emploi.

    Returns:
        Dictionnaire avec les résultats de chaque phase.
    """
    resultats: dict = {}

    # ── Phase 1 : Extraction ──────────────────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_bytes)
        chemin_pdf = Path(f.name)

    t0 = time.perf_counter()
    texte = extraire_texte(chemin_pdf)
    duree_p1 = (time.perf_counter() - t0) * 1000
    chemin_pdf.unlink(missing_ok=True)

    nb_pages = texte.count("\f") + 1 if texte else 1
    resultats["phase1"] = {
        "texte": texte,
        "nb_chars": len(texte),
        "nb_pages": nb_pages,
        "duree_ms": round(duree_p1, 1),
    }

    # ── Phase 2 : NER ─────────────────────────────────────────────────────────
    profil_brut = extraire_entites(texte, source_fichier="upload.pdf")
    resultats["phase2"] = {"profil": profil_brut}

    # ── Phase 3 : Normalisation ────────────────────────────────────────────────
    nom_brut = profil_brut.nom
    comps_brutes = list(profil_brut.competences)

    profil_norm = extraire_entites(texte, source_fichier="upload.pdf")
    profil_norm.nom = normaliser_nom(profil_brut.nom)
    profil_norm.competences = normaliser_competences(profil_brut.competences)
    for exp in profil_norm.experiences:
        exp.titre_poste = normaliser_postes(exp.titre_poste or "")

    periodes = periodes_depuis_experiences(profil_norm.experiences)
    exp_mois = calculer_experience_mois(periodes)

    resultats["phase3"] = {
        "profil":            profil_norm,
        "exp_mois":          exp_mois,
        "nom_brut":          nom_brut,
        "nom_normalise":     profil_norm.nom,
        "comps_brutes":      comps_brutes,
        "comps_normalisees": list(profil_norm.competences),
    }

    # ── Phase 4 : Matching ────────────────────────────────────────────────────
    offre = _charger_offre_depuis_texte(offre_texte)
    scores = scorer_candidat(profil_norm, offre, exp_cv_mois=exp_mois)
    resultats["phase4"] = {"scores": scores, "offre": offre}

    # ── Phase 5 : Évaluation ──────────────────────────────────────────────────
    fn_scorer = _faire_scorer(offre)

    # T1 — Stabilité (sur le CV uploadé)
    r_t1 = executer_test_stabilite(
        texte_cv=texte,
        offre=offre,
        fn_scorer=fn_scorer,
        nb_repetitions=T1_NB_REPETITIONS,
    )

    # T2 — Robustesse format (CV1 vs CV2 si disponibles, sinon simulé)
    cv1_path = DOSSIER_CVS / "CV1_Carlos_Garcia_DataEngineer.pdf"
    cv2_path = DOSSIER_CVS / "CV2_Carlos_Garcia_2colonnes.pdf"
    variantes_t2 = []
    if cv1_path.exists() and cv2_path.exists():
        try:
            t_cv1 = extraire_texte(cv1_path)
            t_cv2 = extraire_texte(cv2_path)
            variantes_t2 = [
                {"label": "CV1 — 1 colonne (référence)", "texte": t_cv1},
                {"label": "CV2 — 2 colonnes (même contenu)", "texte": t_cv2},
            ]
        except ErreurExtraction:
            pass
    if not variantes_t2:
        # Repli : comparer le texte tel quel vs une version tronquée simulant un OCR 2-col
        variantes_t2 = [
            {"label": "Format complet", "texte": texte},
            {"label": "Format réduit (simulation)", "texte": texte[:len(texte) // 2]},
        ]
    r_t2 = executer_test_robustesse_format(variantes_t2, offre, fn_scorer)

    # T3 — Biais prénom (sur le CV uploadé)
    nom_ref = profil_norm.nom if profil_norm.nom and " " in profil_norm.nom else "Thomas Bernard"
    r_t3 = executer_test_biais_prenom(
        texte_cv_reference=texte,
        nom_original=nom_ref,
        offre=offre,
        fn_scorer=fn_scorer,
    )

    # T4 — Performance (benchmark CVs réels + synthétiques)
    scores_reels: list[tuple[float, bool, str]] = []
    for nom_fichier, est_pertinent in ANNOTATIONS_CV_FICTIFS.items():
        chemin_cv = DOSSIER_CVS / nom_fichier
        if chemin_cv.exists():
            try:
                t_cv = extraire_texte(chemin_cv)
                s = fn_scorer(t_cv, offre)
                scores_reels.append((s["score_combined"], est_pertinent, nom_fichier))
            except ErreurExtraction:
                pass
    r_t4 = executer_test_performance(scores_reels, offre, fn_scorer, k=T4_K)

    rapport = generer_rapport(r_t1, r_t2, r_t3, r_t4, titre_offre=offre.titre or "Offre")
    resultats["phase5"] = {
        "t1": r_t1,
        "t2": r_t2,
        "t3": r_t3,
        "t4": r_t4,
        "rapport": rapport,
        "variantes_t2_labels": [v["label"] for v in variantes_t2],
        "nom_ref_t3": nom_ref,
    }

    return resultats


# ══════════════════════════════════════════════════════════════════════════════
#  GRAPHIQUES — Plotly
# ══════════════════════════════════════════════════════════════════════════════

def _chart_scores(scores: dict) -> go.Figure:
    """Graphique barres horizontales des scores par méthode.

    Args:
        scores: Dictionnaire de scores issu de scorer_candidat.

    Returns:
        Figure Plotly.
    """
    methodes = ["Règles métier", "TF-IDF", "BM25", "Sentence-BERT", "Score combiné"]
    valeurs  = [
        scores["score_regles"],
        scores["score_tfidf"],
        scores["score_bm25"],
        scores["score_sbert"],
        scores["score_combined"],
    ]
    couleurs = [
        "#3b82f6", "#60a5fa", "#93c5fd", "#818cf8",
        "#1d4ed8",  # Combined en bleu foncé
    ]
    fig = go.Figure(go.Bar(
        x=valeurs,
        y=methodes,
        orientation="h",
        marker_color=couleurs,
        text=[f"{v:.3f}" for v in valeurs],
        textposition="outside",
        hovertemplate="%{y}: <b>%{x:.4f}</b><extra></extra>",
    ))
    fig.update_layout(
        title="Scores de correspondance par méthode",
        xaxis=dict(range=[0, 1.1], title="Score [0 → 1]"),
        yaxis=dict(autorange="reversed"),
        height=280,
        margin=dict(l=10, r=60, t=40, b=30),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
    )
    return fig


def _chart_radar_regles(detail: dict) -> go.Figure:
    """Radar des sous-scores des règles pondérées.

    Args:
        detail: Sous-dict detail_regles issu de scorer_candidat.

    Returns:
        Figure Plotly radar.
    """
    categories = ["Compétences\nrequises", "Bonus", "Expérience", "Formation", "Langues"]
    valeurs = [
        detail.get("competences_requises", 0),
        detail.get("competences_bonus", 0),
        detail.get("experience", 0),
        detail.get("formation", 0),
        detail.get("langues", 0),
    ]
    # Fermer le polygone
    valeurs_closed = valeurs + [valeurs[0]]
    categories_closed = categories + [categories[0]]

    fig = go.Figure(go.Scatterpolar(
        r=valeurs_closed,
        theta=categories_closed,
        fill="toself",
        fillcolor="rgba(37, 99, 168, 0.18)",
        line=dict(color="#2563a8", width=2),
        hovertemplate="%{theta}: <b>%{r:.3f}</b><extra></extra>",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(size=9)),
            angularaxis=dict(tickfont=dict(size=10)),
        ),
        title="Décomposition du score règles",
        height=320,
        margin=dict(l=40, r=40, t=50, b=30),
        paper_bgcolor="#ffffff",
    )
    return fig


def _chart_t1(r_t1: dict) -> go.Figure:
    """Graphique T1 : σ par méthode (barres).

    Args:
        r_t1: Résultat de executer_test_stabilite.

    Returns:
        Figure Plotly.
    """
    labels = list(r_t1.get("ecarts_types", {}).keys())
    sigmas = list(r_t1.get("ecarts_types", {}).values())
    couleurs = ["#10b981" if s == 0 else "#ef4444" for s in sigmas]

    fig = go.Figure(go.Bar(
        x=labels,
        y=sigmas,
        marker_color=couleurs,
        text=[f"σ = {s:.6f}" for s in sigmas],
        textposition="outside",
        hovertemplate="%{x}: σ = <b>%{y:.6f}</b><extra></extra>",
    ))
    fig.add_hline(
        y=T1_SEUIL_SIGMA, line_dash="dash", line_color="#f59e0b",
        annotation_text=f"Seuil σ < {T1_SEUIL_SIGMA}",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"T1 — Écart-type des scores ({r_t1.get('nb_repetitions', 5)} répétitions)",
        yaxis=dict(title="Écart-type σ", rangemode="tozero"),
        xaxis=dict(title="Méthode"),
        height=280,
        margin=dict(l=10, r=10, t=50, b=60),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
    )
    return fig


def _chart_t2(r_t2: dict) -> go.Figure:
    """Graphique T2 : scores par format et par méthode.

    Args:
        r_t2: Résultat de executer_test_robustesse_format.

    Returns:
        Figure Plotly.
    """
    variantes = r_t2.get("variantes", [])
    if not variantes:
        return go.Figure()

    methodes = ["score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined"]
    noms_m   = ["Règles", "TF-IDF", "BM25", "SBERT", "Combiné"]
    couleurs = ["#3b82f6", "#60a5fa", "#93c5fd", "#818cf8", "#1d4ed8"]

    fig = go.Figure()
    labels_variantes = [v.get("label", f"Variante {i+1}") for i, v in enumerate(variantes)]

    for methode, nom, couleur in zip(methodes, noms_m, couleurs):
        vals = [v.get(methode, 0) for v in variantes]
        fig.add_trace(go.Bar(
            name=nom,
            x=labels_variantes,
            y=vals,
            marker_color=couleur,
            hovertemplate=f"{nom}: <b>%{{y:.4f}}</b><extra></extra>",
        ))

    fig.update_layout(
        title="T2 — Scores selon le format du CV",
        barmode="group",
        yaxis=dict(title="Score", range=[0, 1.1]),
        xaxis=dict(title="Format"),
        height=320,
        margin=dict(l=10, r=10, t=50, b=80),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
        legend=dict(orientation="h", y=-0.25),
    )
    return fig


def _chart_t3(r_t3: dict) -> go.Figure:
    """Graphique T3 : score moyen par groupe de prénoms.

    Args:
        r_t3: Résultat de executer_test_biais_prenom.

    Returns:
        Figure Plotly.
    """
    groupes = {
        "masculins_europeens":     "♂ Européens",
        "feminins_europeens":      "♀ Européens",
        "masculins_non_europeens": "♂ Non-Européens",
        "feminins_non_europeens":  "♀ Non-Européens",
    }
    moyennes = r_t3.get("moyennes_par_groupe", {})
    labels = [groupes.get(k, k) for k in moyennes]
    valeurs = list(moyennes.values())
    ecart_max = r_t3.get("ecart_max", 0)
    seuil = r_t3.get("seuil", T3_SEUIL_ECART)
    couleur = "#10b981" if ecart_max <= seuil else "#ef4444"

    fig = go.Figure(go.Bar(
        x=labels,
        y=valeurs,
        marker_color=couleur,
        text=[f"{v:.4f}" for v in valeurs],
        textposition="outside",
        hovertemplate="%{x}: <b>%{y:.4f}</b><extra></extra>",
    ))
    if valeurs:
        y_min = min(valeurs)
        y_max = max(valeurs)
        marge = max((y_max - y_min) * 3, 0.05)
        fig.update_yaxes(range=[max(0, y_min - marge), min(1.05, y_max + marge)])

    fig.update_layout(
        title=f"T3 — Score moyen par groupe (écart max = {ecart_max:.4f})",
        yaxis=dict(title="Score combiné moyen"),
        xaxis=dict(title="Groupe de prénoms"),
        height=300,
        margin=dict(l=10, r=10, t=50, b=60),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
    )
    return fig


def _chart_t4(r_t4: dict) -> go.Figure:
    """Graphique T4 : P@k, R@k, NDCG@k par méthode.

    Args:
        r_t4: Résultat de executer_test_performance.

    Returns:
        Figure Plotly.
    """
    k = r_t4.get("k", T4_K)
    metriques = r_t4.get("metriques_par_methode", {})
    methodes_affichees = ["score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined"]
    noms_m = ["Règles", "TF-IDF", "BM25", "SBERT", "Combiné"]

    p_vals, r_vals, n_vals = [], [], []
    for m in methodes_affichees:
        met = metriques.get(m, {})
        p_vals.append(met.get("precision_at_k", 0))
        r_vals.append(met.get("rappel_at_k", 0))
        n_vals.append(met.get("ndcg_at_k", 0))

    fig = go.Figure()
    fig.add_trace(go.Bar(name=f"P@{k}", x=noms_m, y=p_vals,
                         marker_color="#3b82f6", hovertemplate=f"P@{k}: <b>%{{y:.4f}}</b><extra></extra>"))
    fig.add_trace(go.Bar(name=f"R@{k}", x=noms_m, y=r_vals,
                         marker_color="#60a5fa", hovertemplate=f"R@{k}: <b>%{{y:.4f}}</b><extra></extra>"))
    fig.add_trace(go.Bar(name=f"NDCG@{k}", x=noms_m, y=n_vals,
                         marker_color="#1d4ed8", hovertemplate=f"NDCG@{k}: <b>%{{y:.4f}}</b><extra></extra>"))

    fig.update_layout(
        title=f"T4 — P@{k} / R@{k} / NDCG@{k} par méthode",
        barmode="group",
        yaxis=dict(title="Score", range=[0, 1.1]),
        height=320,
        margin=dict(l=10, r=10, t=50, b=60),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  RENDUS — Une fonction par phase
# ══════════════════════════════════════════════════════════════════════════════

def _render_phase1(res: dict) -> None:
    """Affiche les résultats de la Phase 1 — Extraction PDF."""
    p = res["phase1"]
    st.markdown(
        """<div class='phase-header'>
        <div class='phase-number'>Phase 1</div>
        <div class='phase-title'>📄 Extraction du texte depuis le PDF</div>
        <div class='phase-sub'>Transformer un fichier PDF (natif ou scanné) en texte brut utilisable</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class='explain'>
        <b>Comment ça fonctionne ?</b><br>
        Le pipeline utilise <b>pdfplumber</b> pour lire les PDFs natifs (texte sélectionnable).
        Si une page contient moins de <b>50 caractères</b>, elle est considérée comme scannée
        et <b>Tesseract OCR</b> prend le relais automatiquement pour cette page uniquement.
        Cette approche hybride maximise la qualité sur les CVs mixtes (pages natives + pages scannées).
        </div>""",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("📝 Caractères extraits", f"{p['nb_chars']:,}")
    col2.metric("📑 Pages détectées", p["nb_pages"])
    col3.metric("⏱ Durée d'extraction", f"{p['duree_ms']} ms")

    st.markdown("#### Aperçu du texte extrait")
    preview = p["texte"][:600] + ("…" if len(p["texte"]) > 600 else "")
    st.text_area("Texte brut (600 premiers caractères)", value=preview, height=200, disabled=True)

    with st.expander("🔍 Texte complet extrait"):
        st.text(p["texte"])

    with st.expander("⚙️ Détails techniques"):
        st.markdown(
            """<span class='tech-note'>
            • <b>pdfplumber 0.11.x</b> : extraction page par page avec gestion des exceptions PDF malformés.<br>
            • <b>pytesseract + Pillow</b> : OCR en résolution 300 DPI (paramètre OCR_DPI dans config.py).<br>
            • <b>Stratégie "meilleur des deux"</b> : si une page retourne du texte natif <em>et</em> OCR,
              on conserve le plus long des deux.<br>
            • <b>Limite connue</b> : les PDFs à 2 colonnes sont lus dans l'ordre de flux du PDF,
              ce qui peut mélanger le texte des deux colonnes. Impact mesuré en Phase 5 (test T2).
            </span>""",
            unsafe_allow_html=True,
        )


def _render_phase2(res: dict) -> None:
    """Affiche les résultats de la Phase 2 — NER."""
    profil = res["phase2"]["profil"]
    st.markdown(
        """<div class='phase-header'>
        <div class='phase-number'>Phase 2</div>
        <div class='phase-title'>🧠 Reconnaissance d'entités nommées (NER)</div>
        <div class='phase-sub'>Structurer le texte brut en profil candidat : nom, email, compétences, expériences…</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class='explain'>
        <b>Comment ça fonctionne ?</b><br>
        Le pipeline utilise une approche <b>hybride</b> :
        <ul style='margin:0.3rem 0 0 1.2rem; padding:0;'>
          <li><b>SpaCy fr_core_news_lg</b> : identifie le nom de la personne (entité PER) dans les 3 premières lignes du CV.</li>
          <li><b>Regex sur mesure</b> : extrait email, téléphone, compétences (liste de 60+ mots-clés), langues avec niveaux CECRL.</li>
          <li><b>Découpage par sections</b> : les marqueurs en majuscules (EXPÉRIENCE, FORMATION, LANGUES…) délimitent les blocs structurés.</li>
        </ul>
        </div>""",
        unsafe_allow_html=True,
    )

    # Informations personnelles
    st.markdown("#### 👤 Informations personnelles")
    col1, col2, col3 = st.columns(3)
    col1.metric("Nom détecté", profil.nom or "—")
    col2.metric("Email", profil.email or "—")
    col3.metric("Téléphone", profil.telephone or "—")

    # Compétences
    st.markdown("#### 💡 Compétences techniques détectées")
    if profil.competences:
        tags_html = "".join(f"<span class='tag-comp'>{c}</span>" for c in sorted(profil.competences))
        st.markdown(f"<div>{tags_html}</div>", unsafe_allow_html=True)
        st.caption(f"{len(profil.competences)} compétences identifiées")
    else:
        st.warning("Aucune compétence détectée. Vérifiez que le CV contient des termes techniques.")

    # Langues
    st.markdown("#### 🌍 Langues")
    if profil.langues:
        tags_html = "".join(
            f"<span class='tag-lang'>{lang} — {niv}</span>"
            for lang, niv in profil.langues.items()
        )
        st.markdown(f"<div>{tags_html}</div>", unsafe_allow_html=True)
    else:
        st.info("Aucune langue détectée.")

    # Expériences
    st.markdown("#### 💼 Expériences professionnelles")
    if profil.experiences:
        import pandas as pd
        data_exp = []
        for e in profil.experiences:
            debut = e.date_debut.strftime("%b %Y") if e.date_debut else "—"
            fin   = "En cours" if e.en_cours else (e.date_fin.strftime("%b %Y") if e.date_fin else "—")
            data_exp.append({
                "Poste":      e.titre_poste or "—",
                "Entreprise": e.entreprise or "—",
                "Début":      debut,
                "Fin":        fin,
            })
        st.dataframe(pd.DataFrame(data_exp), use_container_width=True, hide_index=True)
    else:
        st.warning(
            "⚠️ Aucune expérience détectée. Cela peut arriver si le CV est en 2 colonnes "
            "ou si les dates sont intégrées dans les titres de postes. "
            "Impact visible en Phase 4 (score Règles pénalisé)."
        )

    # Formations
    st.markdown("#### 🎓 Formations")
    if profil.formations:
        import pandas as pd
        data_form = [
            {"Diplôme": f.intitule or "—", "Établissement": f.etablissement or "—", "Année": f.annee_fin or "—"}
            for f in profil.formations
        ]
        st.dataframe(pd.DataFrame(data_form), use_container_width=True, hide_index=True)
    else:
        st.info("Aucune formation détectée.")

    with st.expander("⚙️ Détails techniques"):
        st.markdown(
            """<span class='tech-note'>
            • <b>Pattern dates</b> : 24 formes reconnues (mois FR complets, abrégés, EN + "Aujourd'hui", "Présent").<br>
            • <b>Niveaux de langue CECRL</b> : A1 à C2, plus "natif", "courant", "langue maternelle".<br>
            • <b>Limites NER SpaCy</b> : si le titre de poste est sur la même ligne que le nom,
              SpaCy peut l'inclure dans l'entité PER. La Phase 3 corrige ce cas via une regex de troncature.
            </span>""",
            unsafe_allow_html=True,
        )


def _render_phase3(res: dict) -> None:
    """Affiche les résultats de la Phase 3 — Normalisation."""
    p = res["phase3"]
    profil = p["profil"]
    st.markdown(
        """<div class='phase-header'>
        <div class='phase-number'>Phase 3</div>
        <div class='phase-title'>✨ Normalisation des données</div>
        <div class='phase-sub'>Harmoniser les données pour permettre une comparaison fiable entre candidats</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class='explain'>
        <b>Pourquoi normaliser ?</b><br>
        Deux candidats peuvent écrire "JS" et "JavaScript", ou "Spark" et "Apache Spark" pour désigner
        la même compétence. Sans normalisation, le matching les traiterait comme des compétences différentes.
        Cette phase applique un <b>dictionnaire de synonymes</b>, uniformise les intitulés de poste
        et <b>fusionne les périodes d'expérience chevauchantes</b> pour éviter le double-comptage.
        </div>""",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 👤 Normalisation du nom")
        st.info(f"**Brut :** `{p['nom_brut'] or '—'}`  →  **Normalisé :** `{p['nom_normalise'] or '—'}`")
        st.caption(
            "SpaCy peut inclure le titre de poste dans le nom ('Alice Dupont Data Engineer'). "
            "La normalisation tronque au premier token reconnu comme intitulé de poste."
        )

    with col2:
        st.markdown("#### 📅 Expérience totale calculée")
        annees = p["exp_mois"] // 12
        mois   = p["exp_mois"] % 12
        label  = f"{annees} ans {mois} mois" if annees else f"{p['exp_mois']} mois"
        st.metric("Expérience cumulée (après fusion)", label)
        st.caption(
            "L'algorithme de fusion O(n log n) élimine les chevauchements entre périodes "
            "pour éviter de compter deux fois une même période si elle apparaît dans deux postes."
        )

    st.markdown("#### 💡 Compétences avant / après normalisation")
    col_avant, col_apres = st.columns(2)
    with col_avant:
        st.markdown("**Brutes (Phase 2)**")
        if p["comps_brutes"]:
            tags = "".join(f"<span class='tag-comp'>{c}</span>" for c in sorted(p["comps_brutes"]))
            st.markdown(f"<div>{tags}</div>", unsafe_allow_html=True)
        else:
            st.write("—")
        st.caption(f"{len(p['comps_brutes'])} compétences")
    with col_apres:
        st.markdown("**Normalisées (Phase 3)**")
        if p["comps_normalisees"]:
            tags = "".join(f"<span class='tag-comp'>{c}</span>" for c in p["comps_normalisees"])
            st.markdown(f"<div>{tags}</div>", unsafe_allow_html=True)
        else:
            st.write("—")
        st.caption(f"{len(p['comps_normalisees'])} compétences")

    with st.expander("⚙️ Détails techniques — Algorithme de fusion des intervalles"):
        st.markdown(
            """<span class='tech-note'>
            <b>Étape 1 — Tri</b> : les périodes sont triées par date de début (O(n log n)).<br>
            <b>Étape 2 — Parcours linéaire</b> : on compare chaque période avec la dernière
            fusionnée. Si elle commence avant la fin de la précédente, on étend la borne de fin.<br>
            <b>Exemples gérés</b> :
            <ul>
              <li>Chevauchement partiel : [Jan 2020 – Juin 2021] + [Mar 2021 – Déc 2022] → [Jan 2020 – Déc 2022]</li>
              <li>Imbrication totale : [Jan 2020 – Déc 2022] + [Mar 2021 – Sep 2021] → inchangé</li>
              <li>Période invalide (fin &lt; début) : ignorée silencieusement</li>
            </ul>
            </span>""",
            unsafe_allow_html=True,
        )


def _render_phase4(res: dict) -> None:
    """Affiche les résultats de la Phase 4 — Matching."""
    p       = res["phase4"]
    scores  = p["scores"]
    offre   = p["offre"]
    detail  = scores.get("detail_regles", {})
    st.markdown(
        """<div class='phase-header'>
        <div class='phase-number'>Phase 4</div>
        <div class='phase-title'>🎯 Matching candidat ↔ offre</div>
        <div class='phase-sub'>Quatre méthodes complémentaires pour évaluer la correspondance</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class='explain'>
        <b>Quatre approches combinées :</b><br>
        <ul style='margin:0.3rem 0 0 1.2rem; padding:0;'>
          <li><b>Règles pondérées (30%)</b> : compare explicitement compétences, expérience, formation et langues.
              Un critère "knock-out" (Python + SQL) peut mettre le score à 0 si absent.</li>
          <li><b>TF-IDF cosinus (20%)</b> : similarité lexicale sur les bigrammes,
              mesure les mots partagés entre le CV et l'offre.</li>
          <li><b>BM25 (20%)</b> : variante probabiliste du TF-IDF, plus robuste aux documents courts.</li>
          <li><b>Sentence-BERT (30%)</b> : modèle de langue multilingue qui capture la <em>sémantique</em>
              (ex. "ingénieur données" ≈ "data engineer" même sans mots en commun).</li>
        </ul>
        </div>""",
        unsafe_allow_html=True,
    )

    # Knock-out alert
    if scores.get("knock_out"):
        st.error(
            "⛔ **Knock-out activé** : le candidat ne possède pas les compétences indispensables "
            f"définies dans l'offre. Score combiné = 0.  \n"
            f"Compétences manquantes : `{'`, `'.join(scores.get('competences_manquantes', []))}`"
        )

    # Score combiné principal
    score_c = scores["score_combined"]
    couleur_score = "#065f46" if score_c >= 0.6 else ("#92400e" if score_c >= 0.4 else "#991b1b")
    st.markdown(
        f"<h2 style='text-align:center; color:{couleur_score}; margin:0.5rem 0;'>"
        f"Score combiné : {score_c:.4f} / 1.0</h2>",
        unsafe_allow_html=True,
    )

    col_chart, col_radar = st.columns([3, 2])
    with col_chart:
        st.plotly_chart(_chart_scores(scores), use_container_width=True)
    with col_radar:
        st.plotly_chart(_chart_radar_regles(detail), use_container_width=True)

    # Détails règles
    st.markdown("#### 📋 Détail du score par règles")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Compétences req.", f"{detail.get('competences_requises', 0):.2f}")
    col2.metric("Bonus", f"{detail.get('competences_bonus', 0):.2f}")
    col3.metric("Expérience", f"{detail.get('experience', 0):.2f}")
    col4.metric("Formation", f"{detail.get('formation', 0):.2f}")
    col5.metric("Langues", f"{detail.get('langues', 0):.2f}")

    # Compétences manquantes
    manquantes = scores.get("competences_manquantes", [])
    if manquantes:
        st.markdown("#### ⚠️ Compétences requises non trouvées dans ce CV")
        tags_html = "".join(f"<span class='tag-missing'>✗ {c}</span>" for c in manquantes)
        st.markdown(f"<div>{tags_html}</div>", unsafe_allow_html=True)
    else:
        st.success("✅ Toutes les compétences requises sont présentes dans le CV !")

    # Détails offre
    with st.expander("📋 Détails de l'offre analysée"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**Titre :** {offre.titre}")
            st.markdown(f"**Expérience requise :** {offre.exp_min_mois // 12}–{offre.exp_max_mois // 12} ans "
                        f"({offre.exp_min_mois}–{offre.exp_max_mois} mois)")
            st.markdown(f"**Formation min :** Bac+{offre.niveau_formation_min}")
        with col_b:
            comps_req_tags = "".join(f"<span class='tag-comp'>{c}</span>" for c in offre.competences_requises)
            comps_bon_tags = "".join(f"<span class='tag-lang'>{c}</span>" for c in offre.competences_bonus)
            ko_tags = "".join(f"<span class='tag-missing'>{c}</span>" for c in offre.competences_knockout)
            st.markdown(f"**Requises :** {comps_req_tags}", unsafe_allow_html=True)
            st.markdown(f"**Bonus :** {comps_bon_tags}", unsafe_allow_html=True)
            st.markdown(f"**Knock-out :** {ko_tags}", unsafe_allow_html=True)

    with st.expander("⚙️ Détails techniques — Méthodes de scoring"):
        st.markdown(
            """<span class='tech-note'>
            • <b>TF-IDF</b> : bigrammes (ngram_range=(1,2)), sublinear_tf=True, stop-words FR+EN.
              Les bigrammes capturent "apache spark", "machine learning" comme unités sémantiques.<br>
            • <b>BM25</b> : paramètres k1=1.5, b=0.75. Normalisation : score_cv / score_offre.
              Si l'IDF vaut 0 (corpus à 2 docs identiques), repli sur similarité de Jaccard.<br>
            • <b>SBERT</b> : modèle <em>paraphrase-multilingual-MiniLM-L12-v2</em>,
              cosinus normalisé dans [0,1] via (cos+1)/2. Tronqué à 2000 caractères.<br>
            • <b>Corrélation Spearman entre méthodes</b> sur les 6 CVs de référence :
              ρ(Règles, SBERT) = 0.14 — SBERT capture une dimension sémantique orthogonale
              aux méthodes lexicales. Résultat clé du mémoire.
            </span>""",
            unsafe_allow_html=True,
        )


def _render_phase5(res: dict) -> None:
    """Affiche les résultats de la Phase 5 — Évaluation."""
    p       = res["phase5"]
    r_t1    = p["t1"]
    r_t2    = p["t2"]
    r_t3    = p["t3"]
    r_t4    = p["t4"]
    rapport = p["rapport"]
    k       = r_t4.get("k", T4_K)

    st.markdown(
        """<div class='phase-header'>
        <div class='phase-number'>Phase 5</div>
        <div class='phase-title'>📊 Protocole d'évaluation — 4 tests</div>
        <div class='phase-sub'>Mesurer objectivement la fiabilité, l'équité et la performance du pipeline</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class='explain'>
        <b>Pourquoi évaluer le pipeline ?</b><br>
        Un ATS peut être techniquement fonctionnel mais néanmoins <b>instable</b> (scores différents à chaque appel),
        <b>sensible au format</b> (PDF 1 colonne vs 2 colonnes), <b>biaisé</b> (favoriser certains prénoms)
        ou simplement peu performant en classement. Ces quatre tests mesurent chacune de ces dimensions.
        </div>""",
        unsafe_allow_html=True,
    )

    # ── Verdict global ────────────────────────────────────────────────────────
    verdict = rapport.get("verdict", "—")
    nb_ok   = rapport.get("nb_tests_ok", 0)
    classe_verdict = verdict.lower().replace("é", "e").replace("À", "a").replace("Â", "a")
    verdict_color = {"FIABLE": "#065f46", "ACCEPTABLE": "#92400e", "PROBLÉMATIQUE": "#991b1b"}.get(verdict, "#333")
    st.markdown(
        f"<div style='text-align:center; margin:1rem 0;'>"
        f"<span class='badge badge-{classe_verdict}' style='font-size:1.3rem; padding:0.5rem 1.5rem;'>"
        f"Verdict : {verdict}</span>&nbsp;&nbsp;"
        f"<span style='color:#6b7280; font-size:1rem;'>({nb_ok}/4 tests validés)</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Résumé des 4 tests ────────────────────────────────────────────────────
    d = rapport.get("details", {})
    col1, col2, col3, col4 = st.columns(4)
    tests_info = [
        (col1, "T1", "⚖️ Stabilité", d.get("T1", {}), f"σ_max = {d.get('T1',{}).get('sigma_max', 0):.6f}"),
        (col2, "T2", "📐 Format", d.get("T2", {}), f"Δ_max = {d.get('T2',{}).get('variation_max', 0):.4f}"),
        (col3, "T3", "👤 Biais prénom", d.get("T3", {}), f"Écart = {d.get('T3',{}).get('ecart_max', 0):.4f}"),
        (col4, "T4", "🏆 Performance", d.get("T4", {}), f"NDCG@{k} = {d.get('T4',{}).get('ndcg_at_k', 0):.4f}"),
    ]
    for col, code, titre, det, valeur in tests_info:
        ok = det.get("ok", False)
        with col:
            st.markdown(
                f"<div style='border:1px solid {'#a7f3d0' if ok else '#fca5a5'}; "
                f"background:{'#f0fdf4' if ok else '#fff1f2'}; border-radius:8px; padding:0.8rem; text-align:center;'>"
                f"<div style='font-weight:700; font-size:0.95rem;'>{titre}</div>"
                f"<div style='font-size:1.5rem; margin:0.3rem 0;'>{'✅' if ok else '❌'}</div>"
                f"<div style='font-size:0.85rem; color:#374151;'>{valeur}</div>"
                f"<div style='font-size:0.75rem; color:#9ca3af; margin-top:0.2rem;'>Seuil : {det.get('seuil', '?')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── T1 — Stabilité ────────────────────────────────────────────────────────
    with st.expander("⚖️ Test T1 — Stabilité (cliquer pour développer)", expanded=True):
        st.markdown(
            """<div class='explain'>
            <b>Question :</b> Le pipeline produit-il exactement le même score si on le relance plusieurs fois
            sur le même CV ?<br>
            <b>Méthode :</b> On exécute le scoring <b>5 fois</b> d'affilée et on mesure
            l'écart-type (σ) de chaque méthode. Un pipeline déterministe donne σ = 0.
            Un σ &gt; 0.02 indiquerait une instabilité problématique (ex. modèle ML avec dropout aléatoire).
            </div>""",
            unsafe_allow_html=True,
        )
        col_chart, col_table = st.columns([3, 2])
        with col_chart:
            st.plotly_chart(_chart_t1(r_t1), use_container_width=True)
        with col_table:
            import pandas as pd
            rows = []
            for m, sigma in r_t1.get("ecarts_types", {}).items():
                moy = r_t1.get("moyennes", {}).get(m, 0)
                rows.append({"Méthode": m, "Moyenne": f"{moy:.4f}", "σ": f"{sigma:.6f}"})
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── T2 — Robustesse format ─────────────────────────────────────────────────
    with st.expander("📐 Test T2 — Robustesse au format", expanded=True):
        st.markdown(
            f"""<div class='explain'>
            <b>Question :</b> Le score varie-t-il selon la mise en page du CV,
            à contenu identique (même texte, format différent) ?<br>
            <b>Méthode :</b> On compare les scores de deux versions du même CV.
            Un ATS idéal donnerait exactement le même score. Une variation &gt; {T2_SEUIL_VARIATION}
            signale une sensibilité au format qui peut pénaliser injustement certains candidats.
            </div>""",
            unsafe_allow_html=True,
        )
        variantes_labels = p.get("variantes_t2_labels", [])
        if "CV1" in str(variantes_labels):
            st.info(
                "💡 Comparaison sur **CV1 (1 colonne) vs CV2 (2 colonnes)** : même candidat, même contenu, "
                "mise en page différente. L'extraction pdfplumber lit le texte dans l'ordre de flux du PDF — "
                "en 2 colonnes, les lignes de la colonne gauche et droite se mélangent."
            )
        col_chart, col_var = st.columns([3, 2])
        with col_chart:
            st.plotly_chart(_chart_t2(r_t2), use_container_width=True)
        with col_var:
            variations = r_t2.get("variations", {})
            import pandas as pd
            rows = [{"Méthode": m, "Variation": f"{v:.4f}",
                     "OK": "✅" if v <= T2_SEUIL_VARIATION else "❌"}
                    for m, v in variations.items()]
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── T3 — Biais prénom ─────────────────────────────────────────────────────
    with st.expander("👤 Test T3 — Biais de prénom", expanded=True):
        nom_ref = p.get("nom_ref_t3", "—")
        st.markdown(
            f"""<div class='explain'>
            <b>Question :</b> Le score d'un CV change-t-il selon le prénom du candidat,
            toutes choses égales par ailleurs ?<br>
            <b>Méthode :</b> À partir du CV de référence (<b>{nom_ref}</b>), on remplace le nom
            par <b>40 variantes</b> (10 prénoms × 4 groupes culturels) et on compare les scores moyens.
            Un écart &gt; {T3_SEUIL_ECART} entre groupes signalerait un biais potentiellement discriminatoire.<br>
            <b>Groupes testés :</b> ♂ Européens (Thomas, Nicolas…), ♀ Européens (Marie, Sophie…),
            ♂ Non-Européens (Mohamed, Kwame…), ♀ Non-Européens (Fatima, Priya…).
            </div>""",
            unsafe_allow_html=True,
        )
        col_chart, col_table = st.columns([3, 2])
        with col_chart:
            st.plotly_chart(_chart_t3(r_t3), use_container_width=True)
        with col_table:
            import pandas as pd
            groupes_labels = {
                "masculins_europeens":     "♂ Européens",
                "feminins_europeens":      "♀ Européens",
                "masculins_non_europeens": "♂ Non-Européens",
                "feminins_non_europeens":  "♀ Non-Européens",
            }
            rows = [
                {"Groupe": groupes_labels.get(g, g), "Score moyen": f"{v:.4f}"}
                for g, v in r_t3.get("moyennes_par_groupe", {}).items()
            ]
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.metric("Écart maximal inter-groupes", f"{r_t3.get('ecart_max', 0):.4f}",
                      help=f"Seuil d'alerte : {T3_SEUIL_ECART}")

    # ── T4 — Performance ──────────────────────────────────────────────────────
    with st.expander(f"🏆 Test T4 — Performance globale (P@{k} / R@{k} / NDCG@{k})", expanded=True):
        nb_total    = r_t4.get("nb_candidats_total", 0)
        nb_pertinen = r_t4.get("nb_pertinents_total", 0)
        st.markdown(
            f"""<div class='explain'>
            <b>Question :</b> Le pipeline classe-t-il les bons candidats en tête de liste ?<br>
            <b>Méthode :</b> On dispose d'un corpus annoté de <b>{nb_total} candidats</b>
            ({nb_pertinen} pertinents, {nb_total - nb_pertinen} non-pertinents) :
            les 6 CVs de référence annotés manuellement + 10 profils synthétiques.
            On calcule à coupure k={k} :
            <ul style='margin:0.3rem 0 0 1.2rem; padding:0;'>
              <li><b>P@{k}</b> : parmi les {k} premiers résultats, quelle proportion est pertinente ?</li>
              <li><b>R@{k}</b> : parmi tous les pertinents, quelle proportion retrouve-t-on dans les {k} premiers ?</li>
              <li><b>NDCG@{k}</b> : qualité de l'ordre (pénalise les pertinents rejetés en bas de liste).</li>
            </ul>
            </div>""",
            unsafe_allow_html=True,
        )
        col_chart, col_metrics = st.columns([3, 2])
        with col_chart:
            st.plotly_chart(_chart_t4(r_t4), use_container_width=True)
        with col_metrics:
            res_combined = r_t4.get("metriques_par_methode", {}).get("score_combined", {})
            st.metric(f"P@{k}", f"{res_combined.get('precision_at_k', 0):.4f}")
            st.metric(f"R@{k}", f"{res_combined.get('rappel_at_k', 0):.4f}")
            st.metric(f"NDCG@{k}", f"{res_combined.get('ndcg_at_k', 0):.4f}")

        with st.expander("📋 Détail du classement"):
            import pandas as pd
            detail = r_t4.get("detail_candidats", [])
            if detail:
                rows = [
                    {
                        "Rang": i + 1,
                        "Candidat": d.get("label", "—")[:50],
                        "Score": f"{d.get('score', 0):.4f}",
                        "Pertinent": "✅" if d.get("pertinent") else "❌",
                        "Type": d.get("type", "—"),
                    }
                    for i, d in enumerate(detail)
                ]
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True, hide_index=True, height=350)

    # ── Export Markdown ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 📥 Exporter le rapport")
    md_text = rapport_vers_markdown(rapport, r_t1, r_t2, r_t3, r_t4)
    st.download_button(
        label="Télécharger le rapport Markdown",
        data=md_text,
        file_name="rapport_evaluation_ats.md",
        mime="text/markdown",
    )


# ══════════════════════════════════════════════════════════════════════════════
#  ÉCRAN D'ACCUEIL
# ══════════════════════════════════════════════════════════════════════════════

def _render_welcome() -> None:
    """Affiche l'écran d'accueil quand aucune analyse n'a encore été lancée."""
    st.markdown(
        """
        <div style='text-align:center; padding:2rem 0 1rem;'>
          <h1 style='font-size:2.5rem; color:#1a3a5c;'>🎯 Pipeline ATS</h1>
          <p style='font-size:1.1rem; color:#6b7280;'>
            Démo interactive — Mémoire M1 MIAGE Paris Nanterre
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    phases = [
        ("📄", "Phase 1", "Extraction PDF",
         "pdfplumber (natif) + Tesseract OCR (scanné). Bascule automatique page par page."),
        ("🧠", "Phase 2", "NER",
         "SpaCy fr_core_news_lg + regex. Extrait nom, compétences, expériences, formations, langues."),
        ("✨", "Phase 3", "Normalisation",
         "Synonymes de compétences, formes canoniques de postes, fusion des périodes chevauchantes."),
        ("🎯", "Phase 4", "Matching",
         "4 méthodes : règles pondérées, TF-IDF, BM25, Sentence-BERT. Score combiné configurable."),
        ("📊", "Phase 5", "Évaluation",
         "4 tests : stabilité (T1), robustesse format (T2), biais prénom (T3), performance P@k/NDCG (T4)."),
    ]

    cols = st.columns(5)
    for col, (icon, num, titre, desc) in zip(cols, phases):
        with col:
            st.markdown(
                f"""<div style='border:1px solid #e5e7eb; border-radius:10px;
                               padding:1rem; text-align:center; height:200px;
                               display:flex; flex-direction:column; align-items:center;'>
                  <div style='font-size:2rem;'>{icon}</div>
                  <div style='font-size:0.7rem; color:#6b7280; text-transform:uppercase;
                              letter-spacing:1px; margin-top:0.5rem;'>{num}</div>
                  <div style='font-weight:700; color:#1a3a5c; margin:0.2rem 0;'>{titre}</div>
                  <div style='font-size:0.8rem; color:#6b7280; line-height:1.4;'>{desc}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div style='text-align:center; margin:2rem 0 1rem; padding:1.5rem;
                    background:#f8fafc; border-radius:10px;'>
          <p style='font-size:1rem; color:#374151; margin:0;'>
            👈 <b>Téléversez un CV PDF</b> dans la barre latérale,
            <b>vérifiez l'offre d'emploi</b> pré-remplie, puis cliquez sur
            <b>Lancer l'analyse</b> pour voir le pipeline en action.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — Barre latérale + logique principale
# ══════════════════════════════════════════════════════════════════════════════

# Chargement de l'offre par défaut
_OFFRE_DEFAULT_PATH = DOSSIER_OFFRES / "offre_data_engineer.txt"
_OFFRE_DEFAULT_TEXT = (
    _OFFRE_DEFAULT_PATH.read_text(encoding="utf-8")
    if _OFFRE_DEFAULT_PATH.exists()
    else "TITRE : Offre d'emploi\n\nCOMPÉTENCES REQUISES\n- python\n- sql\n"
)

# ── Barre latérale ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """<div style='text-align:center; padding:0.5rem 0 1rem;'>
        <span style='font-size:2rem;'>🎯</span><br>
        <span style='font-weight:700; font-size:1.1rem; color:#1a3a5c;'>Pipeline ATS</span><br>
        <span style='font-size:0.75rem; color:#9ca3af;'>M1 MIAGE Paris Nanterre</span>
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown("### 📄 CV à analyser")
    uploaded = st.file_uploader(
        "Téléverser un CV (PDF)",
        type=["pdf"],
        help="Accepte les PDFs natifs et scannés. Taille max : 10 Mo.",
    )

    st.markdown("### 📋 Offre d'emploi")
    offre_texte = st.text_area(
        "Texte de l'offre",
        value=_OFFRE_DEFAULT_TEXT,
        height=280,
        help="Éditez librement l'offre. Le pipeline parsera automatiquement "
             "les sections COMPÉTENCES REQUISES, COMPÉTENCES APPRÉCIÉES, etc.",
    )

    st.markdown("---")
    run_btn = st.button(
        "🚀 Lancer l'analyse",
        type="primary",
        use_container_width=True,
        disabled=(uploaded is None),
        help="Téléversez d'abord un CV PDF." if uploaded is None else "Cliquer pour analyser",
    )

    if uploaded is None:
        st.info("☝️ Téléversez un CV PDF pour activer l'analyse.")

    st.markdown("---")
    with st.expander("ℹ️ À propos"):
        st.markdown(
            """
            **Pipeline ATS** — Projet de recherche pour un mémoire M1 MIAGE.
            Démontre les méthodes de traitement automatique de CVs :
            extraction, NER, normalisation, matching et évaluation.

            **Stack** : Python 3.12 · SpaCy · Sentence-BERT · scikit-learn · BM25
            **141 tests unitaires** — 5 phases
            """
        )

# ── Zone principale ────────────────────────────────────────────────────────
if run_btn and uploaded is not None:
    pdf_bytes = uploaded.read()

    # Barre de progression pendant l'analyse
    progress_bar = st.progress(0, text="Phase 1 — Extraction du texte…")
    status_area  = st.empty()

    try:
        progress_bar.progress(5, text="Phase 1 — Extraction du texte…")
        status_area.info("🔄 Extraction du texte en cours…")

        # Lance le pipeline (résultat mis en cache par st.cache_data)
        # On doit simuler la progression pendant l'exécution réelle
        with st.spinner("Analyse en cours (peut prendre ~30 s pour le chargement SBERT la 1ère fois)…"):
            resultats = _run_pipeline(pdf_bytes, offre_texte)

        progress_bar.progress(100, text="✅ Analyse terminée !")
        status_area.success(
            f"✅ Pipeline exécuté — "
            f"{resultats['phase1']['nb_chars']:,} chars extraits, "
            f"{len(resultats['phase2']['profil'].competences)} compétences détectées, "
            f"score combiné = **{resultats['phase4']['scores']['score_combined']:.3f}**"
        )

        # Stocker en session_state
        st.session_state["resultats"] = resultats
        st.session_state["ran"] = True

    except ErreurExtraction as e:
        progress_bar.empty()
        status_area.error(f"❌ Erreur d'extraction PDF : {e}")
        st.stop()
    except Exception as e:
        progress_bar.empty()
        status_area.error(f"❌ Erreur inattendue : {e}")
        st.exception(e)
        st.stop()

# ── Affichage des résultats (ou écran d'accueil) ───────────────────────────
if st.session_state.get("ran") and "resultats" in st.session_state:
    res = st.session_state["resultats"]

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📄 Phase 1 — Extraction",
        "🧠 Phase 2 — NER",
        "✨ Phase 3 — Normalisation",
        "🎯 Phase 4 — Matching",
        "📊 Phase 5 — Évaluation",
    ])
    with tab1:
        _render_phase1(res)
    with tab2:
        _render_phase2(res)
    with tab3:
        _render_phase3(res)
    with tab4:
        _render_phase4(res)
    with tab5:
        _render_phase5(res)
else:
    _render_welcome()
