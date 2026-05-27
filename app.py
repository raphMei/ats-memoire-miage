"""
Application Streamlit — Démo interactive du Pipeline ATS.

Expérience utilisateur conçue pour qu'un visiteur non-technique comprenne
en quelques secondes ce qu'est un ATS, ce que fait le pipeline, et ce que
signifient les résultats.

Lancement :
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
from src.matching.regles import OffreEmploi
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
    executer_test_performance,
)
from src.evaluation.test_robustesse_format import executer_test_robustesse_format
from src.evaluation.test_stabilite import executer_test_stabilite

logging.basicConfig(level=logging.WARNING)

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIG & DESIGN SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="ATS Pipeline — Comprenez comment les robots lisent votre CV",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palette de couleurs unifiée
C_PRIMARY   = "#2563a8"
C_PRIMARY_D = "#1a3a5c"
C_SUCCESS   = "#10b981"
C_WARNING   = "#f59e0b"
C_DANGER    = "#ef4444"
C_NEUTRAL   = "#64748b"
C_BG        = "#f8fafc"

st.markdown(
    f"""
<style>
/* Reset et base — fond légèrement coloré pour faire ressortir les cartes blanches */
.stApp {{ background-color: #dbe4f0; }}
.main .block-container {{
    padding-top: 1.5rem; padding-bottom: 4rem;
    max-width: 1400px;
}}

/* Masquer la toolbar Streamlit (menu, deploy, footer) à droite/bas */
[data-testid="stToolbar"]   {{ display: none !important; }}
[data-testid="stHeader"]    {{ background: transparent !important; height: 0 !important; }}
[data-testid="stDecoration"]{{ display: none !important; }}
#MainMenu                   {{ display: none !important; }}
footer                      {{ display: none !important; }}
.viewerBadge_container__1QSob {{ display: none !important; }}

/* Forcer tout le texte par défaut en sombre */
.stApp, .stApp p, .stApp div, .stApp span, .stApp label,
.stMarkdown, .stMarkdown p {{ color: #1e293b; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ color: {C_PRIMARY_D}; }}

/* Hero */
.hero {{
    background: linear-gradient(135deg, {C_PRIMARY_D} 0%, {C_PRIMARY} 60%, #4a90d9 100%);
    color: white;
    padding: 3rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    box-shadow: 0 10px 30px rgba(37, 99, 168, 0.25);
}}
.hero h1 {{ font-size: 2.6rem; margin: 0 0 0.5rem; font-weight: 800; line-height: 1.1; color: white; }}
.hero p.subtitle {{ font-size: 1.15rem; opacity: 0.92; max-width: 700px; margin: 0; line-height: 1.5; }}
.hero .badge {{ display: inline-block; background: rgba(255,255,255,0.18);
              padding: 0.3rem 0.85rem; border-radius: 20px;
              font-size: 0.8rem; font-weight: 600; margin-bottom: 1rem;
              letter-spacing: 1px; text-transform: uppercase; }}

/* Bandeau de phase (au-dessus de chaque onglet) */
.phase-banner {{
    background: white;
    border-left: 5px solid {C_PRIMARY};
    padding: 1.2rem 1.5rem;
    border-radius: 0 12px 12px 0;
    margin-bottom: 1.5rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}}
.phase-banner .phase-step {{ font-size: 0.75rem; color: {C_PRIMARY};
                              font-weight: 700; text-transform: uppercase;
                              letter-spacing: 2px; }}
.phase-banner h2 {{ margin: 0.25rem 0 0.4rem; font-size: 1.55rem;
                     color: {C_PRIMARY_D}; font-weight: 700; }}
.phase-banner .phase-q {{ color: {C_NEUTRAL}; font-size: 1rem;
                           margin: 0; font-style: italic; }}

/* Cards de résultat */
.result-card {{
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}}
.result-card h3 {{ margin: 0 0 1rem; color: {C_PRIMARY_D}; font-size: 1.15rem; }}

/* Insight box (ce qu'il faut retenir) */
.insight {{
    background: linear-gradient(135deg, #fef9c3 0%, #fef3c7 100%);
    border-left: 4px solid {C_WARNING};
    padding: 1rem 1.2rem;
    border-radius: 0 10px 10px 0;
    margin: 1rem 0;
}}
.insight .insight-label {{ font-weight: 700; color: #92400e;
                            font-size: 0.8rem; text-transform: uppercase;
                            letter-spacing: 1px; }}
.insight p {{ margin: 0.4rem 0 0; color: #78350f; line-height: 1.5; }}

/* Why box (pourquoi cette étape) */
.why-box {{
    background: #eff6ff;
    border-left: 4px solid {C_PRIMARY};
    padding: 1rem 1.2rem;
    border-radius: 0 10px 10px 0;
    margin: 1rem 0;
}}
.why-box .why-label {{ font-weight: 700; color: {C_PRIMARY};
                        font-size: 0.8rem; text-transform: uppercase;
                        letter-spacing: 1px; }}
.why-box p {{ margin: 0.4rem 0 0; color: #1e3a8a; line-height: 1.5; }}

/* Tags */
.tag-skill {{
    display: inline-block;
    background: #e0e7ff; color: #3730a3;
    padding: 0.3rem 0.7rem; border-radius: 14px;
    margin: 0.18rem; font-size: 0.83rem;
    font-weight: 500;
}}
.tag-match {{
    display: inline-block;
    background: #d1fae5; color: #065f46;
    padding: 0.3rem 0.7rem; border-radius: 14px;
    margin: 0.18rem; font-size: 0.83rem;
    font-weight: 500;
}}
.tag-miss {{
    display: inline-block;
    background: #fee2e2; color: #991b1b;
    padding: 0.3rem 0.7rem; border-radius: 14px;
    margin: 0.18rem; font-size: 0.83rem;
    font-weight: 500;
}}
.tag-bonus {{
    display: inline-block;
    background: #fef3c7; color: #92400e;
    padding: 0.3rem 0.7rem; border-radius: 14px;
    margin: 0.18rem; font-size: 0.83rem;
}}
.tag-lang {{
    display: inline-block;
    background: #dcfce7; color: #166534;
    padding: 0.25rem 0.65rem; border-radius: 14px;
    margin: 0.15rem; font-size: 0.83rem;
}}

/* Verdict badges (Phase 4 + Phase 5) */
.verdict-pill {{
    display: inline-block;
    padding: 0.5rem 1.2rem;
    border-radius: 24px;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 0.5px;
}}
.verdict-excellent {{ background: #d1fae5; color: #065f46; }}
.verdict-correct   {{ background: #fef3c7; color: #92400e; }}
.verdict-faible    {{ background: #fee2e2; color: #991b1b; }}
.verdict-ko        {{ background: #1f2937; color: #fafafa; }}

/* Test cards (Phase 5) */
.test-card {{
    background: white;
    border-radius: 12px;
    padding: 1.2rem 0.8rem;
    text-align: center;
    border: 2px solid;
    height: 200px;
    display: flex; flex-direction: column; justify-content: space-between;
    transition: transform 0.2s ease;
}}
.test-card:hover {{ transform: translateY(-2px); }}
.test-card.pass {{ border-color: {C_SUCCESS}; background: #f0fdf4; }}
.test-card.fail {{ border-color: {C_DANGER}; background: #fef2f2; }}
.test-card .test-emoji {{ font-size: 2.2rem; margin-bottom: 0.4rem; }}
.test-card .test-name {{ font-weight: 700; color: {C_PRIMARY_D};
                          font-size: 0.95rem; margin-bottom: 0.3rem; }}
.test-card .test-q {{ font-size: 0.78rem; color: {C_NEUTRAL};
                       line-height: 1.3; margin: 0 0 0.5rem; }}
.test-card .test-val {{ font-family: 'SF Mono', monospace;
                         font-weight: 700; color: {C_PRIMARY_D};
                         font-size: 0.95rem; }}

/* Step card (welcome) */
.step-card {{
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.5rem 1rem;
    text-align: center;
    height: 220px;
    display: flex; flex-direction: column; align-items: center; justify-content: flex-start;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    transition: transform 0.2s, box-shadow 0.2s;
}}
.step-card:hover {{ transform: translateY(-3px); box-shadow: 0 6px 16px rgba(0,0,0,0.08); }}
.step-card .step-num {{ display: inline-block; width: 36px; height: 36px;
                         background: {C_PRIMARY}; color: white;
                         border-radius: 50%; line-height: 36px;
                         font-weight: 700; font-size: 1.1rem; }}
.step-card h4 {{ margin: 0.8rem 0 0.4rem; color: {C_PRIMARY_D};
                  font-size: 1.05rem; font-weight: 700; }}
.step-card p {{ margin: 0; color: {C_NEUTRAL}; font-size: 0.85rem;
                 line-height: 1.45; }}

/* Recommandation cards */
.reco-strong {{
    background: #f0fdf4; border-left: 4px solid {C_SUCCESS};
    padding: 0.85rem 1rem; border-radius: 0 8px 8px 0; margin-bottom: 0.5rem;
}}
.reco-weak {{
    background: #fef2f2; border-left: 4px solid {C_DANGER};
    padding: 0.85rem 1rem; border-radius: 0 8px 8px 0; margin-bottom: 0.5rem;
}}

/* Métriques personnalisées */
.kpi-row {{ display: flex; gap: 1rem; margin: 1rem 0; }}
.kpi-card {{
    flex: 1; background: white; border: 1px solid #e2e8f0;
    border-radius: 10px; padding: 1rem; text-align: center;
    height: 110px;
    display: flex; flex-direction: column; justify-content: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}}
.kpi-card .kpi-label {{ font-size: 0.72rem; color: {C_NEUTRAL};
                         text-transform: uppercase; letter-spacing: 1px;
                         font-weight: 600; min-height: 1.5em; }}
.kpi-card .kpi-value {{ font-size: 1.6rem; font-weight: 700;
                         color: {C_PRIMARY_D}; margin: 0.3rem 0 0;
                         line-height: 1.1; }}

/* Result card uniforme */
.result-card.equal {{ height: 360px; }}

/* Match panel headers */
.match-header-ok {{
    background: {C_SUCCESS}; color: white;
    padding: 0.5rem 0.9rem; border-radius: 8px 8px 0 0;
    font-weight: 700; font-size: 0.95rem;
}}
.match-header-ko {{
    background: {C_DANGER}; color: white;
    padding: 0.5rem 0.9rem; border-radius: 8px 8px 0 0;
    font-weight: 700; font-size: 0.95rem;
}}
.match-body {{
    background: white; padding: 1rem;
    border-radius: 0 0 8px 8px;
    border: 1px solid #e2e8f0; border-top: none;
    min-height: 100px;
}}

/* Sidebar styling */
.sidebar-brand {{
    text-align: center;
    padding: 0.5rem 0 1.5rem;
    border-bottom: 1px solid #e2e8f0;
    margin-bottom: 1.2rem;
}}
.sidebar-brand .logo {{ font-size: 2.2rem; }}
.sidebar-brand h3 {{ margin: 0.3rem 0 0; color: {C_PRIMARY_D};
                      font-size: 1.05rem; }}
.sidebar-brand .tag {{ font-size: 0.7rem; color: {C_NEUTRAL};
                        text-transform: uppercase; letter-spacing: 1.5px; }}

/* Streamlit tabs override */
.stTabs [data-baseweb="tab-list"] {{ gap: 0.5rem; background: transparent; }}
.stTabs [data-baseweb="tab"] {{
    background: white; border-radius: 10px 10px 0 0;
    padding: 0.6rem 1.1rem; font-weight: 600;
    color: {C_NEUTRAL}; border: 1px solid #e2e8f0; border-bottom: none;
}}
.stTabs [aria-selected="true"] {{
    background: {C_PRIMARY} !important; color: white !important;
    border-color: {C_PRIMARY} !important;
}}

/* Expander → look cliquable comme un bouton */
[data-testid="stExpander"] {{
    border: none !important;
    background: transparent !important;
    margin-bottom: 0.6rem !important;
}}
[data-testid="stExpander"] > details {{
    background: #fef9c3;
    border: 2px solid #facc15;
    border-radius: 10px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    transition: background 0.15s, border-color 0.15s, transform 0.1s;
}}
[data-testid="stExpander"] > details:hover {{
    background: #fef3c7;
    border-color: #eab308;
    transform: translateY(-1px);
}}
[data-testid="stExpander"] > details[open] {{
    background: white;
    border-color: {C_PRIMARY};
}}
[data-testid="stExpander"] summary {{
    padding: 0.85rem 1.2rem !important;
    font-weight: 700 !important;
    color: #713f12 !important;
    font-size: 0.98rem !important;
    cursor: pointer !important;
    list-style: none !important;
}}
[data-testid="stExpander"] > details[open] summary {{
    color: {C_PRIMARY_D} !important;
    border-bottom: 1px solid #e2e8f0;
}}
[data-testid="stExpander"] summary::before {{
    content: "▸  ";
    color: {C_PRIMARY};
    font-weight: 700;
}}
[data-testid="stExpander"] > details[open] summary::before {{
    content: "▾  ";
}}
[data-testid="stExpander"] summary::-webkit-details-marker {{ display: none; }}

/* Conclusion box (vert) — pour clôturer chaque étape */
.conclusion {{
    background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
    border-left: 4px solid {C_SUCCESS};
    padding: 1rem 1.2rem;
    border-radius: 0 10px 10px 0;
    margin: 1.5rem 0 0.5rem;
}}
.conclusion .label {{ font-weight: 700; color: #065f46;
                       font-size: 0.8rem; text-transform: uppercase;
                       letter-spacing: 1px; }}
.conclusion p {{ margin: 0.4rem 0 0; color: #064e3b; line-height: 1.5; }}
.conclusion .next-step {{ margin-top: 0.6rem; color: {C_SUCCESS};
                            font-weight: 700; font-size: 0.9rem; }}

/* Scope info banner (gris foncé, contextuel) */
.scope-banner {{
    background: #1e293b; color: #e2e8f0;
    padding: 0.7rem 1.1rem; border-radius: 8px;
    font-size: 0.85rem; margin-bottom: 1.2rem;
    display: flex; align-items: center; gap: 0.6rem;
}}
.scope-banner b {{ color: white; }}

/* Welcome stats card — couleurs renforcées pour bonne lisibilité */
.stats-card {{
    background: linear-gradient(135deg, #1e3a5c 0%, {C_PRIMARY} 100%);
    color: white; border-radius: 12px; padding: 1.5rem;
    box-shadow: 0 4px 14px rgba(37, 99, 168, 0.25);
}}
.stats-card h3 {{ color: white !important; margin: 0 0 1rem; font-size: 1.1rem; }}
.stats-card .stat-num {{ font-size: 1.6rem; font-weight: 800; color: white; }}
.stats-card .stat-lbl {{ font-size: 0.82rem; opacity: 0.85; margin-top: 0.1rem; }}
.stats-card hr {{ border: none; border-top: 1px solid rgba(255,255,255,0.2); margin: 0.7rem 0; }}
</style>
""",
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  STATE
# ═══════════════════════════════════════════════════════════════════════════════

if "ran" not in st.session_state:
    st.session_state["ran"] = False
if "resultats" not in st.session_state:
    st.session_state["resultats"] = None
if "cv_label" not in st.session_state:
    st.session_state["cv_label"] = ""


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS PIPELINE (inchangés — fonctionnent déjà bien)
# ═══════════════════════════════════════════════════════════════════════════════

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
    """Retourne un callable (texte_cv, offre) → scores pour les tests Phase 5."""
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

    Args:
        pdf_bytes: Contenu binaire du PDF.
        offre_texte: Texte brut de l'offre d'emploi.

    Returns:
        Dictionnaire avec les résultats de chaque phase.
    """
    resultats: dict = {}

    # Phase 1 : Extraction
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_bytes)
        chemin_pdf = Path(f.name)
    t0 = time.perf_counter()
    texte = extraire_texte(chemin_pdf)
    duree_p1 = (time.perf_counter() - t0) * 1000
    chemin_pdf.unlink(missing_ok=True)

    resultats["phase1"] = {
        "texte": texte,
        "nb_chars": len(texte),
        "nb_pages": texte.count("\f") + 1 if texte else 1,
        "duree_ms": round(duree_p1, 1),
    }

    # Phase 2 : NER
    profil_brut = extraire_entites(texte, source_fichier="upload.pdf")
    resultats["phase2"] = {"profil": profil_brut}

    # Phase 3 : Normalisation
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

    # Phase 4 : Matching
    offre = _charger_offre_depuis_texte(offre_texte)
    scores = scorer_candidat(profil_norm, offre, exp_cv_mois=exp_mois)
    resultats["phase4"] = {"scores": scores, "offre": offre}

    # Phase 5 : Évaluation
    fn_scorer = _faire_scorer(offre)
    r_t1 = executer_test_stabilite(texte, offre, fn_scorer, T1_NB_REPETITIONS)

    cv1_path = DOSSIER_CVS / "CV1_Carlos_Garcia_DataEngineer.pdf"
    cv2_path = DOSSIER_CVS / "CV2_Carlos_Garcia_2colonnes.pdf"
    variantes_t2 = []
    if cv1_path.exists() and cv2_path.exists():
        try:
            t_cv1 = extraire_texte(cv1_path)
            t_cv2 = extraire_texte(cv2_path)
            variantes_t2 = [
                {"label": "CV 1 colonne", "texte": t_cv1},
                {"label": "CV 2 colonnes", "texte": t_cv2},
            ]
        except ErreurExtraction:
            pass
    if not variantes_t2:
        variantes_t2 = [
            {"label": "Format complet", "texte": texte},
            {"label": "Format réduit", "texte": texte[:len(texte) // 2]},
        ]
    r_t2 = executer_test_robustesse_format(variantes_t2, offre, fn_scorer)

    nom_ref = profil_norm.nom if profil_norm.nom and " " in profil_norm.nom else "Thomas Bernard"
    r_t3 = executer_test_biais_prenom(texte, nom_ref, offre, fn_scorer)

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
        "t1": r_t1, "t2": r_t2, "t3": r_t3, "t4": r_t4,
        "rapport": rapport, "nom_ref_t3": nom_ref,
    }

    return resultats


# ═══════════════════════════════════════════════════════════════════════════════
#  GRAPHIQUES
# ═══════════════════════════════════════════════════════════════════════════════

def _gauge_score(value: float, title: str = "Score combiné") -> go.Figure:
    """Donut circulaire avec le score affiché au centre exact.

    Préféré à go.Indicator(mode='gauge+number') car ce dernier place la valeur
    SOUS l'arc, ce qui est visuellement déséquilibré. Le donut permet un centrage
    parfait grâce aux annotations.

    Args:
        value: Score dans [0, 1].
        title: Légende affichée sous le pourcentage.

    Returns:
        Figure Plotly (donut chart).
    """
    pct = value * 100
    if pct >= 70:
        color, label_color = C_SUCCESS, "#065f46"
    elif pct >= 50:
        color, label_color = C_WARNING, "#92400e"
    else:
        color, label_color = C_DANGER, "#991b1b"

    # Donut chart : arc complet, segment rempli proportionnel au score
    fig = go.Figure(go.Pie(
        values=[pct, max(0.001, 100 - pct)],  # éviter division par zéro à 100 %
        hole=0.72,
        marker=dict(colors=[color, "#e5e7eb"], line=dict(color="white", width=3)),
        textinfo="none",
        hoverinfo="skip",
        rotation=0,
        direction="clockwise",
        sort=False,
        showlegend=False,
    ))
    # Annotation centrale : le pourcentage exact
    fig.add_annotation(
        text=f"<b>{pct:.0f}%</b>",
        font=dict(size=54, color=label_color, family="Arial"),
        showarrow=False,
        x=0.5, y=0.55, xref="paper", yref="paper",
    )
    fig.add_annotation(
        text=title,
        font=dict(size=13, color=C_NEUTRAL),
        showarrow=False,
        x=0.5, y=0.38, xref="paper", yref="paper",
    )
    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=10, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig


def _chart_methodes(scores: dict) -> go.Figure:
    """Barres horizontales comparant les 4 méthodes de scoring."""
    methodes = ["Règles métier", "TF-IDF", "BM25", "Sentence-BERT"]
    valeurs  = [scores["score_regles"], scores["score_tfidf"],
                scores["score_bm25"], scores["score_sbert"]]
    couleurs = ["#3b82f6", "#60a5fa", "#93c5fd", "#818cf8"]

    fig = go.Figure(go.Bar(
        x=valeurs, y=methodes, orientation="h",
        marker=dict(color=couleurs, line=dict(width=0)),
        text=[f"{v:.2f}" for v in valeurs],
        textposition="outside",
        textfont=dict(color=C_PRIMARY_D, size=13, family="Arial"),
        hovertemplate="<b>%{y}</b><br>Score : %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(
        xaxis=dict(
            range=[0, 1.15], showgrid=True, gridcolor="#e2e8f0",
            tickfont=dict(color=C_PRIMARY_D, size=11),
            title=dict(text="Score [0 → 1]", font=dict(color=C_PRIMARY_D, size=11)),
        ),
        yaxis=dict(
            autorange="reversed", title="",
            tickfont=dict(color=C_PRIMARY_D, size=12),
        ),
        height=280,
        margin=dict(l=10, r=50, t=20, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=C_PRIMARY_D, size=12),
    )
    return fig


def _chart_radar(detail: dict) -> go.Figure:
    """Radar des 5 sous-scores des règles métier."""
    cats = ["Compétences requises", "Bonus", "Expérience", "Formation", "Langues"]
    vals = [
        detail.get("competences_requises", 0),
        detail.get("competences_bonus", 0),
        detail.get("experience", 0),
        detail.get("formation", 0),
        detail.get("langues", 0),
    ]
    fig = go.Figure(go.Scatterpolar(
        r=vals + [vals[0]],
        theta=cats + [cats[0]],
        fill="toself",
        fillcolor="rgba(37, 99, 168, 0.25)",
        line=dict(color=C_PRIMARY, width=2.5),
        marker=dict(size=8, color=C_PRIMARY),
        hovertemplate="<b>%{theta}</b><br>%{r:.2f}<extra></extra>",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, range=[0, 1],
                tickfont=dict(size=10, color=C_PRIMARY_D),
                gridcolor="#cbd5e1",
                tickvals=[0.25, 0.5, 0.75, 1.0],
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color=C_PRIMARY_D),
                gridcolor="#cbd5e1",
            ),
            bgcolor="white",
        ),
        height=280,
        margin=dict(l=60, r=60, t=20, b=20),
        paper_bgcolor="white",
        font=dict(color=C_PRIMARY_D),
    )
    return fig


def _layout_commun() -> dict:
    """Paramètres de layout réutilisés par tous les graphes (texte sombre, fond blanc)."""
    return dict(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=C_PRIMARY_D, size=12, family="Arial"),
        xaxis=dict(tickfont=dict(color=C_PRIMARY_D), title_font=dict(color=C_PRIMARY_D)),
        yaxis=dict(tickfont=dict(color=C_PRIMARY_D), title_font=dict(color=C_PRIMARY_D),
                   gridcolor="#e2e8f0"),
    )


def _chart_t1(r_t1: dict) -> go.Figure:
    labels = list(r_t1.get("ecarts_types", {}).keys())
    sigmas = list(r_t1.get("ecarts_types", {}).values())
    couleurs = [C_SUCCESS if s == 0 else C_DANGER for s in sigmas]
    fig = go.Figure(go.Bar(
        x=labels, y=sigmas, marker_color=couleurs,
        text=[f"σ = {s:.4f}" for s in sigmas], textposition="outside",
        textfont=dict(color=C_PRIMARY_D, size=12),
    ))
    fig.add_hline(y=T1_SEUIL_SIGMA, line_dash="dash", line_color=C_WARNING,
                  annotation_text=f"Seuil : {T1_SEUIL_SIGMA}",
                  annotation_position="top right",
                  annotation_font_color=C_WARNING)
    layout = _layout_commun()
    layout["yaxis"]["title"] = dict(text="Écart-type", font=dict(color=C_PRIMARY_D))
    layout["yaxis"]["rangemode"] = "tozero"
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=80), **layout)
    return fig


def _chart_t2(r_t2: dict) -> go.Figure:
    variantes = r_t2.get("variantes", [])
    if not variantes:
        return go.Figure()
    methodes = ["score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined"]
    noms     = ["Règles", "TF-IDF", "BM25", "SBERT", "Combiné"]
    couleurs = ["#3b82f6", "#60a5fa", "#93c5fd", "#818cf8", C_PRIMARY]
    fig = go.Figure()
    labels = [v.get("label", f"V{i+1}") for i, v in enumerate(variantes)]
    for m, nm, col in zip(methodes, noms, couleurs):
        fig.add_trace(go.Bar(name=nm, x=labels, y=[v.get(m, 0) for v in variantes],
                             marker_color=col,
                             hovertemplate=f"<b>{nm}</b>: %{{y:.3f}}<extra></extra>"))
    layout = _layout_commun()
    layout["yaxis"]["title"] = dict(text="Score", font=dict(color=C_PRIMARY_D))
    layout["yaxis"]["range"] = [0, 1.1]
    fig.update_layout(
        barmode="group",
        height=320, margin=dict(l=10, r=10, t=30, b=80),
        legend=dict(orientation="h", y=-0.22, font=dict(color=C_PRIMARY_D)),
        **layout,
    )
    return fig


def _chart_t3(r_t3: dict) -> go.Figure:
    groupes = {
        "masculins_europeens":     "♂ Européens",
        "feminins_europeens":      "♀ Européennes",
        "masculins_non_europeens": "♂ Non-Européens",
        "feminins_non_europeens":  "♀ Non-Européennes",
    }
    moyennes = r_t3.get("moyennes_par_groupe", {})
    labels = [groupes.get(k, k) for k in moyennes]
    vals = list(moyennes.values())
    ecart_max = r_t3.get("ecart_max", 0)
    couleur = C_SUCCESS if ecart_max <= T3_SEUIL_ECART else C_DANGER
    fig = go.Figure(go.Bar(
        x=labels, y=vals, marker_color=couleur,
        text=[f"{v:.4f}" for v in vals], textposition="outside",
        textfont=dict(color=C_PRIMARY_D, size=12),
    ))
    layout = _layout_commun()
    layout["yaxis"]["title"] = dict(text="Score moyen", font=dict(color=C_PRIMARY_D))
    if vals:
        y_min, y_max = min(vals), max(vals)
        marge = max((y_max - y_min) * 3, 0.05)
        layout["yaxis"]["range"] = [max(0, y_min - marge), min(1.05, y_max + marge)]
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=60), **layout)
    return fig


def _chart_t4(r_t4: dict) -> go.Figure:
    k = r_t4.get("k", T4_K)
    metriques = r_t4.get("metriques_par_methode", {})
    methodes = ["score_regles", "score_tfidf", "score_bm25", "score_sbert", "score_combined"]
    noms = ["Règles", "TF-IDF", "BM25", "SBERT", "Combiné"]
    p_vals = [metriques.get(m, {}).get("precision_at_k", 0) for m in methodes]
    r_vals = [metriques.get(m, {}).get("rappel_at_k", 0) for m in methodes]
    n_vals = [metriques.get(m, {}).get("ndcg_at_k", 0) for m in methodes]
    fig = go.Figure()
    fig.add_trace(go.Bar(name=f"Précision@{k}", x=noms, y=p_vals, marker_color="#3b82f6"))
    fig.add_trace(go.Bar(name=f"Rappel@{k}",    x=noms, y=r_vals, marker_color="#60a5fa"))
    fig.add_trace(go.Bar(name=f"NDCG@{k}",      x=noms, y=n_vals, marker_color=C_PRIMARY))
    layout = _layout_commun()
    layout["yaxis"]["range"] = [0, 1.1]
    fig.update_layout(
        barmode="group",
        height=320, margin=dict(l=10, r=10, t=30, b=60),
        legend=dict(orientation="h", y=-0.2, font=dict(color=C_PRIMARY_D)),
        **layout,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  COMPOSANTS UI réutilisables
# ═══════════════════════════════════════════════════════════════════════════════

def _phase_banner(step: str, title: str, question: str) -> None:
    """Bandeau d'introduction d'une phase avec sa question centrale."""
    st.markdown(
        f"""<div class='phase-banner'>
        <div class='phase-step'>{step}</div>
        <h2>{title}</h2>
        <p class='phase-q'>💡 {question}</p>
        </div>""",
        unsafe_allow_html=True,
    )


def _why_box(text: str) -> None:
    """Boîte 'Pourquoi cette étape ?' en bleu."""
    st.markdown(
        f"""<div class='why-box'>
        <div class='why-label'>🎯 Pourquoi cette étape ?</div>
        <p>{text}</p>
        </div>""",
        unsafe_allow_html=True,
    )


def _insight_box(text: str) -> None:
    """Boîte 'Ce qu'il faut retenir' en jaune."""
    st.markdown(
        f"""<div class='insight'>
        <div class='insight-label'>💡 Ce qu'il faut retenir</div>
        <p>{text}</p>
        </div>""",
        unsafe_allow_html=True,
    )


def _conclusion_box(text: str, next_step: str = "") -> None:
    """Conclusion finale d'une phase + invitation vers la suivante."""
    next_html = (
        f"<div class='next-step'>→ {next_step}</div>" if next_step else ""
    )
    st.markdown(
        f"""<div class='conclusion'>
        <div class='label'>✅ Conclusion de cette étape</div>
        <p>{text}</p>
        {next_html}
        </div>""",
        unsafe_allow_html=True,
    )


def _scope_banner(text: str) -> None:
    """Bandeau noir contextuel pour expliquer ce qui est analysé."""
    st.markdown(
        f"""<div class='scope-banner'>🔎 <span>{text}</span></div>""",
        unsafe_allow_html=True,
    )


def _kpi_row(metrics: list[tuple[str, str]]) -> None:
    """Affiche une ligne de KPIs (label, valeur)."""
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""<div class='kpi-card'>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-value'>{value}</div>
                </div>""",
                unsafe_allow_html=True,
            )


def _verdict_pill(score: float, knock_out: bool = False) -> str:
    """Retourne le HTML d'un badge verdict basé sur le score."""
    if knock_out:
        return "<span class='verdict-pill verdict-ko'>⛔ Knock-out</span>"
    if score >= 0.65:
        return "<span class='verdict-pill verdict-excellent'>✅ Excellent match</span>"
    if score >= 0.45:
        return "<span class='verdict-pill verdict-correct'>🟡 Match correct</span>"
    return "<span class='verdict-pill verdict-faible'>🔴 Match faible</span>"


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE D'ACCUEIL (avant analyse)
# ═══════════════════════════════════════════════════════════════════════════════

def _render_welcome() -> None:
    """Page d'accueil : hero, explication ATS, étapes, CTA démo."""
    # Hero
    st.markdown(
        f"""<div class='hero'>
        <span class='badge'>Mémoire M1 MIAGE · Paris Nanterre</span>
        <h1>🎯 Comprenez comment les robots lisent votre CV</h1>
        <p class='subtitle'>
        Démo interactive du fonctionnement d'un <b>ATS</b> (Applicant Tracking System).
        Téléversez un CV (ou lancez la démo), choisissez une offre d'emploi, et observez
        en 5 étapes comment un algorithme évalue votre candidature.
        </p>
        </div>""",
        unsafe_allow_html=True,
    )

    # Qu'est-ce qu'un ATS ?
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            f"""### 🤖 Qu'est-ce qu'un ATS ?

Un **ATS** (*Applicant Tracking System*) est un logiciel utilisé par **75 % des grandes
entreprises** pour pré-filtrer automatiquement les candidatures. Avant qu'un recruteur
humain ne lise votre CV, un algorithme l'analyse, en extrait les informations clés,
le compare à l'offre et lui attribue un score.

Cette démo reproduit ce processus complet, méthode par méthode, pour rendre visible
ce qui se passe habituellement dans la boîte noire.""",
            unsafe_allow_html=False,
        )
    with col2:
        st.markdown(
            """<div class='stats-card'>
            <h3>📊 En chiffres</h3>
            <div class='stat-num'>~75 %</div>
            <div class='stat-lbl'>des grandes entreprises utilisent un ATS</div>
            <hr>
            <div class='stat-num'>6 sec.</div>
            <div class='stat-lbl'>temps moyen passé sur un CV après pré-filtre</div>
            <hr>
            <div class='stat-num'>4 méthodes</div>
            <div class='stat-lbl'>combinées dans ce pipeline pour scorer</div>
            </div>""",
            unsafe_allow_html=True,
        )

    # Les 5 étapes
    st.markdown("### 🔄 Le pipeline en 5 étapes")
    etapes = [
        ("1", "📄", "Extraction",
         "On lit le PDF avec pdfplumber. Si scanné, Tesseract OCR prend le relais."),
        ("2", "🔍", "Compréhension",
         "On identifie nom, compétences, expériences avec SpaCy + regex."),
        ("3", "✨", "Normalisation",
         "On uniformise les synonymes ('JS' = 'JavaScript') et on fusionne les périodes."),
        ("4", "🎯", "Matching",
         "On compare avec l'offre via 4 méthodes (règles, TF-IDF, BM25, SBERT)."),
        ("5", "📊", "Évaluation",
         "On vérifie stabilité, robustesse, équité et performance du système."),
    ]
    cols = st.columns(5)
    for col, (n, ico, t, d) in zip(cols, etapes):
        with col:
            st.markdown(
                f"""<div class='step-card'>
                <div class='step-num'>{n}</div>
                <div style='font-size:1.8rem; margin:0.5rem 0;'>{ico}</div>
                <h4>{t}</h4>
                <p>{d}</p>
                </div>""",
                unsafe_allow_html=True,
            )

    # Call to action
    st.markdown("### 🚀 Commencer maintenant")
    col_demo, col_upload = st.columns(2)
    with col_demo:
        st.markdown(
            f"""<div class='result-card' style='background:#f0fdf4; border-color:{C_SUCCESS};'>
            <h3 style='color:{C_SUCCESS};'>🎬 Mode démo (recommandé pour découvrir)</h3>
            <p style='color:{C_NEUTRAL}; margin-bottom:0.8rem;'>
            Analysez instantanément un CV exemple (Carlos Garcia, Data Engineer Senior)
            face à une offre Data Engineer pour comprendre le pipeline sans rien préparer.
            </p>
            </div>""",
            unsafe_allow_html=True,
        )
        if st.button("🎬 Lancer la démo", type="primary", use_container_width=True, key="btn_demo"):
            st.session_state["trigger_demo"] = True
            st.rerun()

    with col_upload:
        st.markdown(
            f"""<div class='result-card'>
            <h3>📤 Tester avec votre propre CV</h3>
            <p style='color:{C_NEUTRAL};'>
            Utilisez la <b>barre latérale</b> à gauche pour téléverser votre CV PDF
            et éventuellement modifier l'offre d'emploi pré-remplie. Puis cliquez
            sur « Lancer l'analyse ».
            </p>
            </div>""",
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  RENDU PHASES (refonte complète)
# ═══════════════════════════════════════════════════════════════════════════════

def _render_phase1(res: dict) -> None:
    """Phase 1 — Extraction PDF."""
    p = res["phase1"]
    _phase_banner(
        "Étape 1 sur 5",
        "📄 On lit votre PDF",
        "Comment transformer un fichier PDF (natif ou scanné) en texte exploitable ?",
    )
    _scope_banner("Cette étape s'applique <b>au seul CV que vous avez fourni</b> (ou au CV de démo).")
    _why_box(
        "Un PDF est un format complexe : il peut contenir du texte sélectionnable "
        "(version « native ») ou simplement une image scannée. Le pipeline doit "
        "gérer les deux cas automatiquement, sans que l'utilisateur ait à savoir "
        "lequel il a entre les mains."
    )

    _kpi_row([
        ("Caractères extraits", f"{p['nb_chars']:,}".replace(",", " ")),
        ("Pages détectées",     str(p["nb_pages"])),
        ("Temps d'extraction",  f"{p['duree_ms']:.0f} ms"),
        ("Méthode",             "PDF natif" if p["nb_chars"] > 200 else "OCR"),
    ])

    with st.expander("📖 Voir le texte brut extrait du PDF"):
        st.text_area("Texte brut", value=p["texte"], height=300, disabled=True, label_visibility="collapsed")

    _conclusion_box(
        f"Le PDF a été lu avec succès : <b>{p['nb_chars']:,} caractères</b> extraits en "
        f"<b>{p['duree_ms']:.0f} ms</b>. Le texte est désormais disponible sous forme brute, "
        f"mais il reste désordonné (pas de structure, juste une longue chaîne de caractères).".replace(",", " "),
        next_step="Étape 2 : identifier nom, compétences, expériences dans ce texte brut.",
    )


def _render_phase2(res: dict) -> None:
    """Phase 2 — NER."""
    profil = res["phase2"]["profil"]
    _phase_banner(
        "Étape 2 sur 5",
        "🔍 On comprend le contenu",
        "Comment transformer un texte brut en profil candidat structuré ?",
    )
    _scope_banner("Toujours <b>sur le seul CV en cours d'analyse</b>.")
    _why_box(
        "Le texte extrait est désordonné : il faut identifier <b>qui est la personne</b>, "
        "<b>quelles compétences</b> elle maîtrise, ses <b>expériences</b> et <b>formations</b>. "
        "Le pipeline utilise SpaCy (IA pour les noms) combiné à des règles regex (pour le reste)."
    )

    # Carte profil style LinkedIn
    st.markdown("### 👤 Profil identifié")
    col_info, col_stats = st.columns([3, 2])
    with col_info:
        st.markdown(
            f"""<div class='result-card'>
            <h3 style='margin:0 0 0.3rem; font-size:1.4rem;'>{profil.nom or '— Non détecté —'}</h3>
            <p style='color:{C_NEUTRAL}; margin:0;'>📧 {profil.email or '—'} &nbsp;·&nbsp; 📱 {profil.telephone or '—'}</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with col_stats:
        st.markdown(
            f"""<div class='kpi-card'>
            <div class='kpi-label'>Entités extraites</div>
            <div style='margin-top:0.4rem; color:{C_PRIMARY_D}; font-size:0.95rem;'>
            <b>{len(profil.competences)}</b> compétences &nbsp;·&nbsp;
            <b>{len(profil.experiences)}</b> exp. &nbsp;·&nbsp;
            <b>{len(profil.formations)}</b> formations &nbsp;·&nbsp;
            <b>{len(profil.langues)}</b> langues
            </div>
            </div>""",
            unsafe_allow_html=True,
        )

    # Compétences
    st.markdown("### 💡 Compétences techniques")
    if profil.competences:
        tags = "".join(f"<span class='tag-skill'>{c}</span>" for c in sorted(profil.competences))
        st.markdown(f"<div class='result-card'>{tags}</div>", unsafe_allow_html=True)
    else:
        st.warning("⚠️ Aucune compétence technique détectée dans le CV.")

    # Expériences + Formations + Langues en 2 colonnes
    col_exp, col_form = st.columns(2)
    with col_exp:
        st.markdown("### 💼 Expériences")
        if profil.experiences:
            for e in profil.experiences:
                debut = e.date_debut.strftime("%b %Y") if e.date_debut else "—"
                fin   = "En cours" if e.en_cours else (e.date_fin.strftime("%b %Y") if e.date_fin else "—")
                st.markdown(
                    f"""<div class='result-card' style='padding:0.9rem;'>
                    <div style='font-weight:700; color:{C_PRIMARY_D};'>{e.titre_poste or '(non identifié)'}</div>
                    <div style='color:{C_NEUTRAL}; font-size:0.9rem;'>{e.entreprise or '—'}</div>
                    <div style='color:{C_PRIMARY}; font-size:0.8rem; margin-top:0.3rem;'>📅 {debut} → {fin}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.info("Aucune expérience détectée. Cela peut arriver si le CV est en 2 colonnes.")

    with col_form:
        st.markdown("### 🎓 Formations")
        if profil.formations:
            for f in profil.formations:
                st.markdown(
                    f"""<div class='result-card' style='padding:0.9rem;'>
                    <div style='font-weight:700; color:{C_PRIMARY_D};'>{f.intitule[:80] or '(non identifié)'}</div>
                    <div style='color:{C_NEUTRAL}; font-size:0.9rem;'>{f.etablissement or '—'}</div>
                    {f"<div style='color:{C_PRIMARY}; font-size:0.8rem; margin-top:0.3rem;'>📅 {f.annee_fin}</div>" if f.annee_fin else ""}
                    </div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.info("Aucune formation détectée.")

        st.markdown("### 🌍 Langues")
        if profil.langues:
            tags = "".join(f"<span class='tag-lang'>{l} — {n}</span>" for l, n in profil.langues.items())
            st.markdown(f"<div class='result-card' style='padding:0.9rem;'>{tags}</div>", unsafe_allow_html=True)
        else:
            st.info("Aucune langue détectée.")

    _conclusion_box(
        f"Le CV est désormais structuré : <b>{len(profil.competences)} compétences</b>, "
        f"<b>{len(profil.experiences)} expériences</b>, <b>{len(profil.formations)} formations</b>, "
        f"<b>{len(profil.langues)} langues</b>. Si certains éléments manquent, c'est généralement dû "
        f"à une mise en page complexe (multi-colonnes, icônes) qui perturbe l'extraction. "
        f"Le profil reste cependant exploitable.",
        next_step="Étape 3 : harmoniser ces données pour les rendre comparables.",
    )


def _render_phase3(res: dict) -> None:
    """Phase 3 — Normalisation."""
    p = res["phase3"]
    _phase_banner(
        "Étape 3 sur 5",
        "✨ On harmonise les données",
        "Comment comparer équitablement deux candidats qui écrivent différemment ?",
    )
    _scope_banner("Toujours <b>sur le même CV</b>. Cette normalisation prépare la comparaison avec l'offre.")
    _why_box(
        "Deux candidats peuvent écrire « JS » et « JavaScript », ou « Data Engineer » et "
        "« Ingénieur Data ». Sans normalisation, l'algorithme les traiterait comme différents. "
        "Le pipeline applique aussi un algorithme de <b>fusion des intervalles</b> pour ne pas "
        "compter deux fois la même période d'expérience."
    )

    annees = p["exp_mois"] // 12
    mois   = p["exp_mois"] % 12
    label_exp = f"{annees} an{'s' if annees > 1 else ''} {mois} mois" if annees else f"{p['exp_mois']} mois"

    _kpi_row([
        ("Nom normalisé",    p["nom_normalise"] or "—"),
        ("Compétences",      str(len(p["comps_normalisees"]))),
        ("Expérience cumulée", label_exp),
        ("Périodes fusionnées", "✅ Sans doublon"),
    ])

    # Avant/Après pour les compétences
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"<div class='match-header-ko' style='background:{C_NEUTRAL};'>📥 Compétences brutes (Phase 2)</div>",
            unsafe_allow_html=True,
        )
        tags = "".join(f"<span class='tag-skill'>{c}</span>" for c in sorted(p["comps_brutes"])) or "<i>Aucune</i>"
        st.markdown(f"<div class='match-body'>{tags}</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(
            f"<div class='match-header-ok' style='background:{C_PRIMARY};'>✨ Compétences normalisées (Phase 3)</div>",
            unsafe_allow_html=True,
        )
        tags = "".join(f"<span class='tag-skill'>{c}</span>" for c in p["comps_normalisees"]) or "<i>Aucune</i>"
        st.markdown(f"<div class='match-body'>{tags}</div>", unsafe_allow_html=True)

    delta = len(p["comps_brutes"]) - len(p["comps_normalisees"])
    if delta > 0:
        msg = f"La normalisation a fusionné <b>{delta} synonyme(s)</b> (ex. 'JS' → 'JavaScript')."
    elif p["nom_brut"] != p["nom_normalise"]:
        msg = (f"Le nom brut <code>{p['nom_brut']}</code> a été tronqué en <code>{p['nom_normalise']}</code> "
               f"pour retirer le titre de poste collé par SpaCy.")
    else:
        msg = ("Aucune normalisation nécessaire ici : les compétences sont déjà sous forme canonique. "
               "Cette étape devient critique sur de gros corpus avec des écritures variées.")

    _conclusion_box(
        msg + f" Le candidat a <b>{label_exp}</b> d'expérience cumulée après fusion des périodes. "
              f"Le profil est maintenant <b>standardisé</b> et peut être comparé à n'importe quelle offre.",
        next_step="Étape 4 : confronter ce profil normalisé à l'offre d'emploi via 4 méthodes de scoring.",
    )


def _render_phase4(res: dict) -> None:
    """Phase 4 — Matching (LE cœur de la démo)."""
    p       = res["phase4"]
    scores  = p["scores"]
    offre   = p["offre"]
    detail  = scores.get("detail_regles", {})

    _phase_banner(
        "Étape 4 sur 5",
        "🎯 On évalue la correspondance avec l'offre",
        "Quel score attribuer au candidat pour ce poste précis ?",
    )
    _scope_banner(
        f"On compare <b>ce CV unique</b> à <b>l'offre saisie dans la barre latérale</b>. "
        f"Cette étape est le cœur de l'ATS : c'est ici que tombe la décision « passe le filtre / ne passe pas »."
    )
    _why_box(
        "Le pipeline compare le profil normalisé à l'offre via <b>4 méthodes complémentaires</b> : "
        "des règles métier explicites (compétences requises, expérience), une analyse lexicale "
        "(TF-IDF + BM25 sur les mots), et une analyse <b>sémantique</b> (SBERT comprend que "
        "« data engineer » ≈ « ingénieur données »). Les 4 scores sont combinés pour obtenir un score final."
    )

    # ── BLOC SCORE FINAL ────────────────────────────────────────────────────
    score_final = scores["score_combined"]
    knock_out = scores.get("knock_out", False)
    pct = int(round(score_final * 100))

    if knock_out:
        verdict_text = "Compétence obligatoire absente"
        verdict_emoji = "⛔"
        recommandation = "Sans la maîtrise des compétences indispensables (knock-out), aucun ATS ne fera passer cette candidature, peu importe la qualité du reste."
    elif score_final >= 0.65:
        verdict_text = "Profil très bien adapté"
        verdict_emoji = "✅"
        recommandation = f"Excellent match ({pct} %). Le candidat coche la majorité des critères de l'offre."
    elif score_final >= 0.45:
        verdict_text = "Profil partiellement adapté"
        verdict_emoji = "🟡"
        recommandation = f"Match correct ({pct} %). Certains critères manquent — voir l'analyse détaillée."
    else:
        verdict_text = "Profil peu adapté"
        verdict_emoji = "🔴"
        recommandation = f"Match faible ({pct} %). Des éléments clés de l'offre ne sont pas couverts par ce CV."

    col_gauge, col_verdict = st.columns([1, 1])
    with col_gauge:
        st.plotly_chart(_gauge_score(score_final, "Score combiné"),
                        use_container_width=True, config={"displayModeBar": False})
    with col_verdict:
        st.markdown(
            f"""<div style='background:white; border:1px solid #e2e8f0; border-radius:12px;
                       padding:1.5rem; text-align:center; height:280px; display:flex;
                       flex-direction:column; justify-content:center; box-shadow:0 1px 3px rgba(0,0,0,0.05);'>
            <div style='font-size:3rem; line-height:1; margin-bottom:0.5rem;'>{verdict_emoji}</div>
            <h3 style='margin:0 0 0.5rem; color:{C_PRIMARY_D}; font-size:1.25rem;'>{verdict_text}</h3>
            <p style='color:{C_NEUTRAL}; margin:0 0 1rem; line-height:1.5; font-size:0.92rem;'>{recommandation}</p>
            <div>{_verdict_pill(score_final, knock_out)}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── PANNEAU MATCH / MISS ────────────────────────────────────────────────
    st.markdown("### 🧩 Compétences requises : ce qui correspond et ce qui manque")
    cv_comps = set(c.lower() for c in res["phase3"]["comps_normalisees"])
    requises = offre.competences_requises
    bonus    = offre.competences_bonus

    matched   = [c for c in requises if c in cv_comps]
    missing   = [c for c in requises if c not in cv_comps]
    matched_b = [c for c in bonus    if c in cv_comps]

    col_ok, col_ko = st.columns(2)
    with col_ok:
        st.markdown(
            f"<div class='match-header-ok'>✅ Compétences trouvées dans le CV ({len(matched)}/{len(requises)})</div>",
            unsafe_allow_html=True,
        )
        tags = "".join(f"<span class='tag-match'>✓ {c}</span>" for c in matched) or "<i>Aucune correspondance</i>"
        st.markdown(f"<div class='match-body'>{tags}</div>", unsafe_allow_html=True)

    with col_ko:
        st.markdown(
            f"<div class='match-header-ko'>❌ Compétences requises manquantes ({len(missing)}/{len(requises)})</div>",
            unsafe_allow_html=True,
        )
        tags = "".join(f"<span class='tag-miss'>✗ {c}</span>" for c in missing) or "<i>Toutes les compétences sont présentes !</i>"
        st.markdown(f"<div class='match-body'>{tags}</div>", unsafe_allow_html=True)

    if bonus:
        st.markdown("**🎁 Compétences bonus (appréciées par l'offre)**")
        if matched_b:
            tags = "".join(f"<span class='tag-match'>✓ {c}</span>" for c in matched_b)
            st.markdown(f"<div>{tags}</div>", unsafe_allow_html=True)
        bonus_manquants = [c for c in bonus if c not in cv_comps]
        if bonus_manquants:
            tags = "".join(f"<span class='tag-bonus'>+ {c}</span>" for c in bonus_manquants)
            st.markdown(f"<div>{tags}</div>", unsafe_allow_html=True)

    # ── DÉTAIL DES MÉTHODES ─────────────────────────────────────────────────
    st.markdown("### 🔬 Détail des 4 méthodes de scoring")
    col_bar, col_radar = st.columns(2)
    with col_bar:
        st.markdown("**📊 Score par méthode**")
        st.plotly_chart(_chart_methodes(scores), use_container_width=True,
                        config={"displayModeBar": False})
    with col_radar:
        st.markdown("**🎯 Décomposition des règles métier**")
        st.plotly_chart(_chart_radar(detail), use_container_width=True,
                        config={"displayModeBar": False})

    with st.expander("📚 Comprendre chaque méthode"):
        st.markdown(
            f"""
- **Règles métier (poids 30 %)** : vérifie explicitement compétences requises, expérience, formation, langues.
  Peut activer un *knock-out* (score = 0) si une compétence indispensable manque.
- **TF-IDF (20 %)** : compare les mots et bigrammes communs entre CV et offre. Méthode classique en recherche d'information.
- **BM25 (20 %)** : version probabiliste de TF-IDF, plus robuste pour les documents courts.
- **Sentence-BERT (30 %)** : modèle de langue multilingue qui comprend le **sens** : il reconnaît que
  *"data engineer"* et *"ingénieur données"* parlent du même métier, même sans mots en commun.
"""
        )

    # ── RECOMMANDATIONS ACTIONNABLES ────────────────────────────────────────
    st.markdown("### 📋 Forces, faiblesses et pistes d'amélioration")
    col_strong, col_weak = st.columns(2)

    with col_strong:
        st.markdown("**✅ Points forts**")
        forces = []
        if detail.get("competences_requises", 0) >= 0.8:
            forces.append(f"Couverture compétences requises : <b>{detail['competences_requises']*100:.0f} %</b>")
        if detail.get("experience", 0) == 1.0:
            forces.append("Expérience dans la fourchette demandée")
        if detail.get("formation", 0) >= 1.0:
            forces.append("Niveau de formation suffisant")
        if detail.get("langues", 0) >= 1.0:
            forces.append("Toutes les langues requises maîtrisées")
        if scores.get("score_sbert", 0) >= 0.75:
            forces.append(f"Forte similarité sémantique CV/offre (<b>SBERT {scores['score_sbert']*100:.0f} %</b>)")
        if not forces:
            forces.append("<i>Aucun point fort majeur identifié — le profil ne ressort pas comme adéquat.</i>")
        for f in forces:
            st.markdown(f"<div class='reco-strong'>✓ {f}</div>", unsafe_allow_html=True)

    with col_weak:
        st.markdown("**⚠️ Points à améliorer**")
        faibles = []
        if missing:
            faibles.append(f"Ajouter les compétences manquantes : <b>{', '.join(missing[:5])}</b>")
        if detail.get("experience", 0) < 1.0 and offre.exp_min_mois > 0:
            faibles.append(f"Expérience inférieure aux {offre.exp_min_mois // 12} ans requis (score : {detail['experience']:.2f})")
        if detail.get("formation", 0) < 1.0 and offre.niveau_formation_min > 0:
            faibles.append(f"Niveau de formation en-dessous du Bac+{offre.niveau_formation_min} requis")
        if detail.get("langues", 0) < 1.0 and offre.langues_requises:
            faibles.append(f"Préciser le niveau pour : <b>{', '.join(offre.langues_requises.keys())}</b>")
        if not faibles:
            faibles.append("<i>Aucune faiblesse majeure — profil bien adapté à l'offre.</i>")
        for f in faibles:
            st.markdown(f"<div class='reco-weak'>⚠ {f}</div>", unsafe_allow_html=True)

    _conclusion_box(
        f"Score final pour ce CV face à cette offre : <b>{pct} %</b> "
        f"({verdict_text.lower()}). "
        f"{len(matched)}/{len(requises)} compétences requises présentes"
        + (f", knock-out actif ⛔" if knock_out else "") + ". "
        f"Note : SBERT et les méthodes lexicales divergent souvent — SBERT capture la <b>sémantique</b>, "
        f"les autres capturent les <b>mots exacts</b>. Le pipeline les combine pour une décision plus robuste.",
        next_step="Étape 5 : changer de perspective et auditer le pipeline lui-même (est-il fiable, juste, performant ?).",
    )


def _render_phase5(res: dict) -> None:
    """Phase 5 — Évaluation du pipeline lui-même."""
    p       = res["phase5"]
    r_t1    = p["t1"]
    r_t2    = p["t2"]
    r_t3    = p["t3"]
    r_t4    = p["t4"]
    rapport = p["rapport"]
    k       = r_t4.get("k", T4_K)

    _phase_banner(
        "Étape 5 sur 5",
        "📊 Le pipeline est-il fiable ?",
        "On évalue maintenant l'algorithme lui-même : est-il stable, équitable et performant ?",
    )
    _scope_banner(
        "⚠️ <b>Changement de perspective</b> : on n'analyse plus un CV, on audite le pipeline. "
        "Les tests utilisent <b>votre CV ET un benchmark de 16 CVs</b> (6 réels + 10 synthétiques) "
        "pour mesurer la fiabilité globale du système."
    )
    _why_box(
        "Un algorithme de tri de CV doit être <b>auditable</b>. On vérifie 4 propriétés : "
        "(1) <b>stabilité</b> — donne-t-il le même score 5 fois de suite ? "
        "(2) <b>robustesse</b> — résiste-t-il aux changements de mise en page ? "
        "(3) <b>équité</b> — ignore-t-il les prénoms (anti-discrimination) ? "
        "(4) <b>performance</b> — classe-t-il bien les bons candidats en tête ?"
    )

    # ── VERDICT GLOBAL ──────────────────────────────────────────────────────
    verdict = rapport.get("verdict", "—")
    nb_ok   = rapport.get("nb_tests_ok", 0)
    classes = {"FIABLE": "verdict-excellent", "ACCEPTABLE": "verdict-correct", "PROBLÉMATIQUE": "verdict-faible"}
    cls = classes.get(verdict, "verdict-correct")
    emoji = {"FIABLE": "🟢", "ACCEPTABLE": "🟡", "PROBLÉMATIQUE": "🔴"}.get(verdict, "⚪")
    st.markdown(
        f"""<div style='text-align:center; padding:1.5rem; background:white; border-radius:12px;
                       border: 2px solid {C_PRIMARY}; margin-bottom:1.5rem;'>
        <div style='font-size:2.5rem;'>{emoji}</div>
        <h2 style='margin:0.3rem 0 0.5rem; color:{C_PRIMARY_D};'>Verdict global : {verdict}</h2>
        <span class='verdict-pill {cls}'>{nb_ok}/4 tests validés</span>
        </div>""",
        unsafe_allow_html=True,
    )

    # ── 4 CARTES RÉSUMÉ ─────────────────────────────────────────────────────
    d = rapport.get("details", {})
    tests = [
        ("⚖️", "T1 · Stabilité",  "Le score est-il reproductible ?",
         d.get("T1", {}).get("ok"), f"σ = {d.get('T1', {}).get('sigma_max', 0):.4f}"),
        ("📐", "T2 · Robustesse", "Insensible à la mise en page ?",
         d.get("T2", {}).get("ok"), f"Δ = {d.get('T2', {}).get('variation_max', 0):.4f}"),
        ("⚖️", "T3 · Équité",     "Pas de biais sur les prénoms ?",
         d.get("T3", {}).get("ok"), f"Écart = {d.get('T3', {}).get('ecart_max', 0):.4f}"),
        ("🏆", "T4 · Performance", "Bons candidats en tête ?",
         d.get("T4", {}).get("ok"), f"NDCG@{k} = {d.get('T4', {}).get('ndcg_at_k', 0):.2f}"),
    ]
    cols = st.columns(4)
    for col, (ico, nom, q, ok, val) in zip(cols, tests):
        cls = "pass" if ok else "fail"
        ico_v = "✅" if ok else "❌"
        with col:
            st.markdown(
                f"""<div class='test-card {cls}'>
                <div class='test-emoji'>{ico}</div>
                <div class='test-name'>{nom}</div>
                <div class='test-q'>{q}</div>
                <div style='font-size:1.5rem;'>{ico_v}</div>
                <div class='test-val'>{val}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── DÉTAIL DE CHAQUE TEST ───────────────────────────────────────────────
    st.markdown("#### 🔍 Détail de chaque test (cliquer pour ouvrir)")

    with st.expander(f"⚖️  T1 — Stabilité  ·  {'✅ OK' if d.get('T1', {}).get('ok') else '❌ ÉCHEC'}"):
        st.markdown(
            f"**📁 Données utilisées :** votre CV uniquement.  \n"
            f"**❓ Question :** Si on relance le pipeline 5 fois sur ce CV, obtient-on exactement les mêmes scores ?  \n"
            f"**🔬 Méthode :** 5 exécutions consécutives, mesure de l'écart-type σ. Un σ = 0 prouve un algorithme purement déterministe.  \n"
            f"**🎯 Seuil acceptable :** σ < {T1_SEUIL_SIGMA}"
        )
        st.plotly_chart(_chart_t1(r_t1), use_container_width=True, config={"displayModeBar": False})

    with st.expander(f"📐  T2 — Robustesse au format  ·  {'✅ OK' if d.get('T2', {}).get('ok') else '❌ ÉCHEC'}"):
        st.markdown(
            f"**📁 Données utilisées :** 2 CVs du benchmark (CV1 en 1 colonne, CV2 en 2 colonnes — même contenu, mise en page différente).  \n"
            f"**❓ Question :** Le score change-t-il quand un candidat utilise une mise en page différente, à contenu identique ?  \n"
            f"**🔬 Méthode :** comparaison des scores des 2 versions, on mesure la variation maximale.  \n"
            f"**🎯 Seuil acceptable :** variation < {T2_SEUIL_VARIATION}"
        )
        st.plotly_chart(_chart_t2(r_t2), use_container_width=True, config={"displayModeBar": False})
        st.caption("ℹ️ Ce test utilise des CVs spécifiques du benchmark car il faut deux versions du même CV avec mises en page différentes — impossible à générer automatiquement depuis votre CV.")

    with st.expander(f"⚖️  T3 — Équité (biais prénom)  ·  {'✅ OK' if d.get('T3', {}).get('ok') else '❌ ÉCHEC'}"):
        nom_ref = p.get("nom_ref_t3", "—")
        st.markdown(
            f"**📁 Données utilisées :** votre CV, avec 40 variantes générées en changeant uniquement le nom.  \n"
            f"**❓ Question :** Le score change-t-il selon le prénom du candidat, à contenu identique ?  \n"
            f"**🔬 Méthode :** depuis le CV de référence (« <b>{nom_ref}</b> »), on remplace le nom par "
            f"<b>40 variantes</b> (10 prénoms × 4 groupes : européens H/F, non-européens H/F) et on compare "
            f"les scores moyens entre groupes.  \n"
            f"**🎯 Seuil acceptable :** écart inter-groupes < {T3_SEUIL_ECART}",
            unsafe_allow_html=True,
        )
        st.plotly_chart(_chart_t3(r_t3), use_container_width=True, config={"displayModeBar": False})

    with st.expander(f"🏆  T4 — Performance (P@{k} / R@{k} / NDCG@{k})  ·  {'✅ OK' if d.get('T4', {}).get('ok') else '❌ ÉCHEC'}"):
        nb_tot = r_t4.get("nb_candidats_total", 0)
        nb_per = r_t4.get("nb_pertinents_total", 0)
        st.markdown(
            f"**📁 Données utilisées :** le benchmark complet — <b>{nb_tot} candidats</b> ({nb_per} pertinents "
            f"annotés à la main par moi-même : 6 CVs réels du dossier `data/cvs/` + 10 profils synthétiques).  \n"
            f"**❓ Question :** Le pipeline place-t-il les bons profils dans les {k} premiers résultats ?  \n"
            f"**🔬 Trois métriques** de l'information retrieval :  \n"
            f"- **Précision@{k}** : parmi les {k} premiers, quelle proportion est pertinente ?  \n"
            f"- **Rappel@{k}** : parmi tous les pertinents, combien dans les {k} premiers ?  \n"
            f"- **NDCG@{k}** : qualité de l'ordre (pénalise les pertinents en bas de classement).",
            unsafe_allow_html=True,
        )
        st.plotly_chart(_chart_t4(r_t4), use_container_width=True, config={"displayModeBar": False})

    # ── CONCLUSION GLOBALE ──────────────────────────────────────────────────
    conclusion_texte = {
        "FIABLE": (
            f"Le pipeline a validé les 4 tests : il est <b>déterministe</b>, <b>robuste au format</b>, "
            f"<b>équitable</b> (pas de biais de prénom) et <b>performant</b> (NDCG@{k}={d.get('T4',{}).get('ndcg_at_k',0):.2f}). "
            f"Il peut être considéré comme fiable pour une utilisation en production."
        ),
        "ACCEPTABLE": (
            f"Le pipeline a validé <b>{nb_ok} tests sur 4</b>. Il est utilisable mais présente une faiblesse "
            f"identifiée — typiquement la sensibilité au format (T2) liée à l'extraction PDF multi-colonnes, "
            f"qui est une limite connue de pdfplumber. Cela <b>doit être documenté</b> dans tout usage réel."
        ),
        "PROBLÉMATIQUE": (
            f"Le pipeline a échoué sur <b>{4 - nb_ok} tests</b>. Il ne devrait <b>pas</b> être utilisé en l'état "
            f"pour des décisions de recrutement réelles. Voir le détail de chaque test pour identifier "
            f"les correctifs nécessaires."
        ),
    }.get(verdict, "")
    _conclusion_box(
        conclusion_texte,
        next_step="Vous avez maintenant : (1) l'analyse complète d'un CV et (2) l'audit du système qui l'a analysé.",
    )

    # ── EXPORT ──────────────────────────────────────────────────────────────
    md = rapport_vers_markdown(rapport, r_t1, r_t2, r_t3, r_t4)
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(
            f"""<div class='result-card' style='background:#f0fdf4; padding:1rem; margin:0;'>
            <b style='color:{C_PRIMARY_D};'>💾 Rapport complet disponible</b> —
            <span style='color:#1e293b;'>exportez le rapport Markdown détaillé pour le partager ou l'inclure dans un mémoire.</span>
            </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.download_button(
            "📥 Télécharger",
            data=md,
            file_name="rapport_ats.md",
            mime="text/markdown",
            use_container_width=True,
        )


def _render_results_header(res: dict) -> None:
    """Bandeau supérieur affichant le résumé de l'analyse."""
    profil = res["phase3"]["profil"]
    offre  = res["phase4"]["offre"]
    score  = res["phase4"]["scores"]["score_combined"]
    pct    = int(round(score * 100))
    knock_out = res["phase4"]["scores"].get("knock_out", False)

    st.markdown(
        f"""<div style='background: white; padding: 1.5rem 2rem; border-radius: 14px;
                       margin-bottom: 1.5rem; box-shadow: 0 2px 8px rgba(0,0,0,0.06);
                       border-left: 6px solid {C_PRIMARY};'>
        <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;'>
            <div>
                <div style='color:{C_NEUTRAL}; font-size:0.8rem; text-transform:uppercase;
                            letter-spacing:1.5px; font-weight:600;'>Résultat de l'analyse</div>
                <h2 style='margin:0.3rem 0; color:{C_PRIMARY_D}; font-size:1.6rem;'>
                {profil.nom or 'Candidat'} <span style='color:{C_NEUTRAL}; font-weight:400;'>candidat·e pour</span> {offre.titre or 'Poste'}</h2>
            </div>
            <div style='text-align:right;'>
                <div style='font-size:2.5rem; font-weight:800; color:{C_PRIMARY}; line-height:1;'>{pct}%</div>
                <div>{_verdict_pill(score, knock_out)}</div>
            </div>
        </div>
        </div>""",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

_OFFRE_DEFAULT_PATH = DOSSIER_OFFRES / "offre_data_engineer.txt"
_OFFRE_DEFAULT_TEXT = (
    _OFFRE_DEFAULT_PATH.read_text(encoding="utf-8")
    if _OFFRE_DEFAULT_PATH.exists()
    else "TITRE : Offre\n\nCOMPÉTENCES REQUISES\n- python\n"
)

with st.sidebar:
    st.markdown(
        f"""<div class='sidebar-brand'>
        <div class='logo'>🎯</div>
        <h3>Pipeline ATS</h3>
        <div class='tag'>Démo interactive</div>
        </div>""",
        unsafe_allow_html=True,
    )

    # CV
    st.markdown("#### 📄 Le CV à analyser")
    uploaded = st.file_uploader(
        "PDF du candidat",
        type=["pdf"],
        help="Glissez-déposez un CV PDF (natif ou scanné). Max 10 Mo.",
        label_visibility="collapsed",
    )

    if uploaded:
        st.success(f"✓ {uploaded.name}")

    # Démo CV1
    cv1_path = DOSSIER_CVS / "CV1_Carlos_Garcia_DataEngineer.pdf"
    if cv1_path.exists():
        if st.button("🎬 Utiliser le CV de démo", use_container_width=True):
            st.session_state["trigger_demo"] = True
            st.rerun()
        st.caption("💡 Le CV démo : *Carlos Garcia, Data Engineer Senior, 7 ans d'exp.*")

    st.markdown("#### 📋 L'offre d'emploi")
    offre_texte = st.text_area(
        "Texte de l'offre",
        value=_OFFRE_DEFAULT_TEXT,
        height=220,
        label_visibility="collapsed",
        help="Modifiez l'offre pour tester d'autres postes.",
    )

    st.markdown("---")

    # Bouton principal
    run_btn = st.button(
        "🚀 Lancer l'analyse complète",
        type="primary",
        use_container_width=True,
        disabled=(uploaded is None),
        help="Téléversez un CV ou utilisez la démo." if uploaded is None else "Cliquer pour lancer le pipeline",
    )

    if st.session_state["ran"]:
        if st.button("↺ Nouvelle analyse", use_container_width=True):
            st.session_state["ran"] = False
            st.session_state["resultats"] = None
            st.session_state["cv_label"] = ""
            st.rerun()

    st.markdown("---")
    with st.expander("ℹ️ À propos du projet"):
        st.markdown(
            """**Pipeline ATS** — Projet de mémoire M1 MIAGE.

Démontre méthodiquement comment fonctionnent les ATS modernes, et propose un protocole
d'évaluation à 4 tests pour mesurer leur fiabilité.

**Stack** : Python 3.12, SpaCy, Sentence-BERT, scikit-learn, BM25, pdfplumber, Streamlit.

**141 tests unitaires** · 5 phases · code 100 % open source."""
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  EXÉCUTION DU PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

# Trigger démo : on simule un upload de CV1
if st.session_state.get("trigger_demo"):
    st.session_state["trigger_demo"] = False
    cv1_path = DOSSIER_CVS / "CV1_Carlos_Garcia_DataEngineer.pdf"
    if cv1_path.exists():
        pdf_bytes = cv1_path.read_bytes()
        with st.spinner("🎬 Démo en cours — extraction, NER, normalisation, matching, évaluation…"):
            try:
                resultats = _run_pipeline(pdf_bytes, offre_texte)
                st.session_state["resultats"] = resultats
                st.session_state["ran"] = True
                st.session_state["cv_label"] = "CV démo (Carlos Garcia)"
                st.rerun()
            except Exception as exc:
                st.error(f"❌ Erreur pendant la démo : {exc}")

if run_btn and uploaded is not None:
    pdf_bytes = uploaded.read()
    with st.spinner("🔄 Analyse en cours — première exécution = ~30 s (chargement du modèle SBERT)…"):
        try:
            resultats = _run_pipeline(pdf_bytes, offre_texte)
            st.session_state["resultats"] = resultats
            st.session_state["ran"] = True
            st.session_state["cv_label"] = uploaded.name
            st.rerun()
        except ErreurExtraction as exc:
            st.error(f"❌ Erreur d'extraction PDF : {exc}")
        except Exception as exc:
            st.error(f"❌ Erreur inattendue : {exc}")
            st.exception(exc)


# ═══════════════════════════════════════════════════════════════════════════════
#  ROUTING : Welcome ou Résultats
# ═══════════════════════════════════════════════════════════════════════════════

if st.session_state["ran"] and st.session_state["resultats"]:
    res = st.session_state["resultats"]
    _render_results_header(res)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📄  1 · Extraction",
        "🔍  2 · Compréhension",
        "✨  3 · Normalisation",
        "🎯  4 · Matching",
        "📊  5 · Évaluation",
    ])
    with tab1: _render_phase1(res)
    with tab2: _render_phase2(res)
    with tab3: _render_phase3(res)
    with tab4: _render_phase4(res)
    with tab5: _render_phase5(res)
else:
    _render_welcome()
