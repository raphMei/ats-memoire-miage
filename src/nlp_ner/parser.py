"""
Module d'analyse linguistique et d'extraction d'entités nommées depuis un CV.

Stratégie hybride :
- Regex pour : email, téléphone, dates (formats FR et EN), langues avec niveaux
- Lexique (config.COMPETENCES_TECHNIQUES) pour la détection des compétences
- Analyse de sections pour : expériences, formations, langues
- SpaCy fr_core_news_lg en complément pour les noms de personnes et lieux

Les CV fictifs utilisent une structure en sections majuscules (PROFIL,
EXPERIENCE PROFESSIONNELLE, FORMATION, COMPETENCES TECHNIQUES, LANGUES).
"""

import logging
import re
from datetime import date
from pathlib import Path
from typing import Optional

import spacy

from config import COMPETENCES_TECHNIQUES, SPACY_MODELE
from src.nlp_ner.profil import Experience, Formation, ProfilCandidat

logger = logging.getLogger(__name__)

# ── Chargement du modèle SpaCy (singleton) ────────────────────────────────────
_nlp: Optional[spacy.language.Language] = None


def _charger_modele() -> spacy.language.Language:
    """Charge le modèle SpaCy une seule fois et le met en cache.

    Returns:
        Modèle SpaCy chargé.

    Raises:
        RuntimeError: Si le modèle n'est pas installé.
    """
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load(SPACY_MODELE)
            logger.info("Modèle SpaCy chargé : %s", SPACY_MODELE)
        except OSError as exc:
            raise RuntimeError(
                f"Modèle SpaCy '{SPACY_MODELE}' introuvable. "
                f"Lancez : python -m spacy download {SPACY_MODELE}"
            ) from exc
    return _nlp


# ── Expressions régulières ────────────────────────────────────────────────────

# Email
_RE_EMAIL = re.compile(r"[\w.+\-]+@[\w.\-]+\.[a-z]{2,}", re.IGNORECASE)

# Téléphone français (0X XX XX XX XX ou +33 X XX XX XX XX)
_RE_TELEPHONE = re.compile(
    r"(?:\+33\s?|0)[1-9](?:[\s.\-]?\d{2}){4}"
)

# Mois en français (minuscules acceptées, abbréviations)
_MOIS_FR = {
    "janvier": 1, "jan": 1, "janv": 1,
    "février": 2, "fevrier": 2, "fév": 2, "fev": 2,
    "mars": 3,
    "avril": 4, "avr": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7, "juil": 7,
    "août": 8, "aout": 8, "aoû": 8,
    "septembre": 9, "sept": 9, "sep": 9,
    "octobre": 10, "oct": 10,
    "novembre": 11, "nov": 11,
    "décembre": 12, "decembre": 12, "déc": 12, "dec": 12,
}

# Mois en anglais
_MOIS_EN = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_MOIS_TOUS = {**_MOIS_FR, **_MOIS_EN}

# Pattern d'un token "mois année" : "Mars 2021", "Jan. 2018", "Sept. 2016"
_PATTERN_MOIS_ANNEE = (
    r"(?:janvier|janv?|février|fevrier|fév?|fev?|mars|avril|avr?|mai|juin|"
    r"juillet|juil?|août|aout|aoû?|septembre|sept?|sep?|octobre|oct?|novembre|nov?|"
    r"décembre|decembre|déc?|dec?|"
    r"january|february|feb?|march|mar?|april|apr?|may|june|jun?|july|jul?|"
    r"august|aug?|september|oct?|november|nov?|december|dec?)"
    r"\.?\s+\d{4}"
)

# Intervalle de dates : "Mars 2021 – Aujourd'hui" ou "Jan 2018 – Fév 2021"
_RE_INTERVALLE = re.compile(
    rf"({_PATTERN_MOIS_ANNEE})\s*[–\-—]\s*"
    rf"(Aujourd['']?hui|En cours|Present|{_PATTERN_MOIS_ANNEE})",
    re.IGNORECASE,
)

# Niveau de langue CECRL (avec "langue maternelle" comme phrase complète)
_NIVEAUX_LANGUE = r"(?:A1|A2|B1|B2|C1|C2|natif|native|langue\s+maternelle|maternelle|courant|professionnel|intermédiaire|intermediaire|débutant|debutant)"
_RE_LANGUE = re.compile(
    rf"(anglais|français|francais|espagnol|allemand|italien|arabe|portugais|"
    rf"chinois|japonais|néerlandais|neerlandais|russe)\s*[:\-]\s*({_NIVEAUX_LANGUE}(?:\s*\([^)]+\))?)",
    re.IGNORECASE,
)
# Langue seule sur sa propre ligne (sans niveau précisé, ex. CV en liste simple)
_RE_LANGUE_SEULE = re.compile(
    r"^(anglais|français|francais|espagnol|allemand|italien|arabe|portugais|"
    r"chinois|japonais|néerlandais|neerlandais|russe|hébreu|hebreu|hindi|coréen|coreen)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Patterns d'années hors parenthèses pour les CV à format non standard
_RE_ANNEE_DEPUIS  = re.compile(r"(?:depuis)\s+(\d{4})\s*(.*)", re.IGNORECASE)
_RE_ANNEE_INTERVALLE_FIN = re.compile(
    r"de\s+\d{4}\s+[àa]\s+(\d{4})\s*(.*)", re.IGNORECASE
)
_RE_ANNEE_BARE = re.compile(r"\b(20\d{2}|199\d)\b")

# Marqueurs de sections (utilisés pour découper le CV en blocs)
_MARQUEURS_SECTIONS = re.compile(
    r"^(PROFIL|EXPÉRIENCE|EXPERIENCE|FORMATION|COMPÉTENCES|COMPETENCES|"
    r"CERTIFICATIONS?|LANGUES?|PROJETS?|PUBLICATIONS?)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)

# Séparateur entre titre de poste et entreprise : " — " ou " - "
_RE_SEPARATEUR_POSTE = re.compile(r"\s*[—\-–]\s*")


# ── Fonctions utilitaires ─────────────────────────────────────────────────────

def _parser_date_mois_annee(texte: str) -> Optional[date]:
    """Convertit "Mois AAAA" en objet date (jour fixé au 1er du mois).

    Args:
        texte: Chaîne comme "Mars 2021" ou "September 2019".

    Returns:
        Objet date ou None si la conversion échoue.
    """
    texte = texte.strip().rstrip(".")
    parties = texte.split()
    if len(parties) < 2:
        return None
    mois_str = parties[0].lower().rstrip(".")
    try:
        annee = int(parties[-1])
    except ValueError:
        return None
    mois = _MOIS_TOUS.get(mois_str)
    if mois is None:
        return None
    try:
        return date(annee, mois, 1)
    except ValueError:
        return None


def _extraire_email(texte: str) -> str:
    """Extrait la première adresse e-mail trouvée dans le texte.

    Args:
        texte: Texte brut du CV.

    Returns:
        Adresse e-mail ou chaîne vide.
    """
    m = _RE_EMAIL.search(texte)
    return m.group(0).lower() if m else ""


def _extraire_telephone(texte: str) -> str:
    """Extrait le premier numéro de téléphone français trouvé.

    Args:
        texte: Texte brut du CV.

    Returns:
        Numéro de téléphone ou chaîne vide.
    """
    m = _RE_TELEPHONE.search(texte)
    return m.group(0).strip() if m else ""


def _extraire_competences(texte: str) -> list[str]:
    """Détecte les compétences techniques via correspondance avec le lexique.

    Chaque terme du lexique COMPETENCES_TECHNIQUES est recherché dans le texte
    (insensible à la casse, correspondance de mot entier).

    Args:
        texte: Texte brut du CV.

    Returns:
        Liste de compétences identifiées (en minuscules, sans doublons, triées).
    """
    texte_lower = texte.lower()
    trouvees: set[str] = set()
    for comp in COMPETENCES_TECHNIQUES:
        # Correspondance mot entier (évite "r" dans "spark")
        pattern = rf"(?<![a-z]){re.escape(comp.lower())}(?![a-z0-9])"
        if re.search(pattern, texte_lower):
            trouvees.add(comp.lower())
    return sorted(trouvees)


def _decouper_sections(texte: str) -> dict[str, str]:
    """Découpe le texte en sections nommées selon les marqueurs majuscules.

    Args:
        texte: Texte brut du CV.

    Returns:
        Dictionnaire {nom_section_normalisé: contenu_texte}.
    """
    sections: dict[str, str] = {}
    lignes = texte.splitlines()
    section_courante = "entete"
    buffer: list[str] = []

    for ligne in lignes:
        if _MARQUEURS_SECTIONS.match(ligne.strip()):
            # Sauvegarde de la section précédente
            sections[section_courante] = "\n".join(buffer).strip()
            section_courante = ligne.strip().lower().split()[0]
            # Normalisation
            section_courante = (
                section_courante
                .replace("é", "e")
                .replace("è", "e")
                .replace("ê", "e")
                .rstrip("s")  # "experiences" → "experience"
            )
            buffer = []
        else:
            buffer.append(ligne)

    sections[section_courante] = "\n".join(buffer).strip()
    return sections


def _extraire_langues(texte: str) -> dict[str, str]:
    """Extrait les langues et leurs niveaux depuis le texte.

    Deux stratégies combinées :
    1. Regex principale : "langue : niveau" (format avec niveau CECRL explicite).
    2. Regex secondaire : langue seule sur sa propre ligne (niveau non précisé,
       fréquent dans les CV à liste simple sans indication CECRL).

    Args:
        texte: Texte de la section langues (ou texte complet).

    Returns:
        Dictionnaire {langue_normalisée: niveau}.
    """
    langues: dict[str, str] = {}
    # Stratégie 1 : format "langue : niveau"
    for m in _RE_LANGUE.finditer(texte):
        langue = m.group(1).lower().replace("français", "francais")
        niveau = m.group(2).strip()
        niveau = re.sub(r"\s*\(.*?\)", "", niveau).strip()
        langues[langue] = niveau

    # Stratégie 2 : langue seule sur sa propre ligne (niveau inconnu → "—")
    # N'écrase pas une langue déjà trouvée avec son niveau via la stratégie 1.
    for m in _RE_LANGUE_SEULE.finditer(texte):
        langue = m.group(1).lower().replace("français", "francais")
        if langue not in langues:
            langues[langue] = "—"

    return langues


def _extraire_nom_spacy(texte: str, nlp: spacy.language.Language) -> str:
    """Extrait le nom du candidat via SpaCy PER sur les premières lignes.

    Stratégie : on analyse uniquement les 3 premières lignes non vides pour
    limiter les faux positifs sur les noms d'entreprises ou de villes.

    Args:
        texte: Texte brut du CV.
        nlp: Modèle SpaCy chargé.

    Returns:
        Nom détecté ou chaîne vide.
    """
    # Les premières lignes contiennent systématiquement le nom du candidat
    premieres_lignes = [l.strip() for l in texte.splitlines() if l.strip()][:3]
    entete = " ".join(premieres_lignes)
    doc = nlp(entete)
    for ent in doc.ents:
        if ent.label_ == "PER":
            return ent.text.strip()
    # Repli : première ligne non vide (heuristique robuste)
    return premieres_lignes[0] if premieres_lignes else ""


def _extraire_lieu_entete(texte: str) -> str:
    """Extrait le lieu de résidence depuis l'en-tête du CV.

    Cherche une ville connue ou un pattern "Ville, France/Pays" dans
    les 5 premières lignes.

    Args:
        texte: Texte brut du CV.

    Returns:
        Lieu détecté ou chaîne vide.
    """
    premieres_lignes = "\n".join(
        [l.strip() for l in texte.splitlines() if l.strip()][:5]
    )
    # Pattern : "Paris, France" ou "Lyon, France"
    m = re.search(r"\b([A-ZÀ-Ÿ][a-zà-ÿ\-]+(?:\s+[A-ZÀ-Ÿ][a-zà-ÿ\-]+)?),\s*(?:France|Belgique|Suisse|Canada)", premieres_lignes)
    if m:
        return m.group(1)
    # Pattern simple : ville seule après le téléphone
    m = re.search(r"\|\s*([A-ZÀ-Ÿ][a-zà-ÿ\-]+)\s*(?:\||$)", premieres_lignes)
    if m:
        return m.group(1)
    return ""


def _extraire_experiences(texte_section: str) -> list[Experience]:
    """Parse le bloc d'expériences professionnelles.

    Repère chaque expérience par la présence d'un intervalle de dates,
    puis extrait le titre de poste, l'entreprise et la ville sur la ligne
    précédente.

    Args:
        texte_section: Contenu de la section "EXPERIENCE PROFESSIONNELLE".

    Returns:
        Liste d'objets Experience.
    """
    experiences: list[Experience] = []
    lignes = texte_section.splitlines()
    i = 0

    while i < len(lignes):
        ligne = lignes[i].strip()
        match_intervalle = _RE_INTERVALLE.search(ligne)

        if match_intervalle:
            # Récupération de la ligne de titre (i-1 ou ligne courante)
            ligne_titre = lignes[i - 1].strip() if i > 0 else ""

            # Parsing de la date
            debut_str = match_intervalle.group(1)
            fin_str = match_intervalle.group(2)
            date_debut = _parser_date_mois_annee(debut_str)
            en_cours = bool(re.match(r"aujourd|en cours|present", fin_str, re.IGNORECASE))
            date_fin = None if en_cours else _parser_date_mois_annee(fin_str)

            # Décomposition "Titre Poste — Entreprise, Ville"
            titre_poste, entreprise, lieu = _parser_ligne_poste(ligne_titre)

            # Si l'intervalle est dans la même ligne que le poste (CV 2 colonnes)
            if not titre_poste:
                # Cherche le titre dans le texte avant l'intervalle
                avant = ligne[: match_intervalle.start()].strip()
                titre_poste, entreprise, lieu = _parser_ligne_poste(avant)

            # Collecte de la description (lignes suivantes jusqu'au prochain titre)
            desc_lignes: list[str] = []
            j = i + 1
            while j < len(lignes):
                l = lignes[j].strip()
                if _RE_INTERVALLE.search(l) or (l.isupper() and len(l) > 3):
                    break
                # Nettoyage artefact pdfplumber (cid:127)
                l_propre = re.sub(r"\(cid:\d+\)", "•", l)
                if l_propre:
                    desc_lignes.append(l_propre)
                j += 1

            experiences.append(
                Experience(
                    titre_poste=titre_poste or "Poste non identifié",
                    entreprise=entreprise,
                    lieu=lieu,
                    date_debut=date_debut,
                    date_fin=date_fin,
                    en_cours=en_cours,
                    description="\n".join(desc_lignes),
                )
            )
            i = j
        else:
            i += 1

    return experiences


def _parser_ligne_poste(ligne: str) -> tuple[str, str, str]:
    """Décompose une ligne "Titre — Entreprise, Ville" en ses trois composantes.

    Args:
        ligne: Ligne brute du titre de poste.

    Returns:
        Tuple (titre_poste, entreprise, lieu).
    """
    if not ligne:
        return "", "", ""

    # Séparation sur tiret long ou em-dash : "Data Engineer Senior — DataFlow SAS, Paris"
    parties = _RE_SEPARATEUR_POSTE.split(ligne, maxsplit=1)
    titre = parties[0].strip()
    entreprise_lieu = parties[1].strip() if len(parties) > 1 else ""

    # Séparation entreprise et ville sur la virgule finale
    entreprise = entreprise_lieu
    lieu = ""
    if "," in entreprise_lieu:
        idx_virgule = entreprise_lieu.rfind(",")
        entreprise = entreprise_lieu[:idx_virgule].strip()
        lieu = entreprise_lieu[idx_virgule + 1:].strip()

    return titre, entreprise, lieu


def _extraire_formations(texte_section: str) -> list[Formation]:
    """Parse le bloc de formations et diplômes.

    Trois formats d'années acceptés :
    1. Parenthèses  : "Master 2 — Paris-Saclay (2016)"
    2. Depuis       : "Licence MIASHS\\nDepuis 2021 Université Paris Cité"
    3. De…à         : "Baccalauréat\\nDe 2019 à 2020 Lycée Hatorah"

    Quand l'année n'est pas sur la ligne du diplôme, la fonction cherche dans
    les 4 lignes suivantes (pour les CV multi-colonnes où date et diplôme sont
    sur des lignes différentes).

    Args:
        texte_section: Contenu de la section "FORMATION" (ou texte complet en repli).

    Returns:
        Liste d'objets Formation.
    """
    formations: list[Formation] = []
    _RE_ANNEE_PARENTH = re.compile(r"\((?:[^)]*?,\s*)?(\d{4})(?:-\d{4})?\)")

    mots_cles_diplome = re.compile(
        r"\b(master|licence|bachelor|bts|bac|brevet|dut|but|ing[eé]nieur|"
        r"doctorat|mba|bootcamp|formation|dipl[oô]me|certificat|baccalaur[eé]at)\b",
        re.IGNORECASE,
    )
    # Marqueurs à ignorer dans la valeur "établissement" extraite d'une ligne adjacente
    _RE_NETTOYER_ETAB = re.compile(
        r"^(?:compétences?|projets?|formation|publications?|langues?)\s+",
        re.IGNORECASE,
    )

    lignes = texte_section.splitlines()
    n = len(lignes)
    i = 0

    while i < n:
        ligne = lignes[i].strip()
        if not ligne:
            i += 1
            continue

        m_kw = mots_cles_diplome.search(ligne)
        m_annee_par = _RE_ANNEE_PARENTH.search(ligne)

        # Passer les lignes sans mot-clé de diplôme ET sans année en parenthèses
        if not m_kw and not m_annee_par:
            i += 1
            continue

        # ── Année dans la ligne courante (parenthèses) ────────────────────────
        annee: Optional[int] = int(m_annee_par.group(1)) if m_annee_par else None
        ligne_propre = _RE_ANNEE_PARENTH.sub("", ligne).strip() if m_annee_par else ligne

        # Partir du mot-clé de diplôme pour ignorer les icônes/infos de gauche
        if m_kw:
            idx = ligne_propre.find(mots_cles_diplome.search(ligne_propre).group() if mots_cles_diplome.search(ligne_propre) else "")
            if idx > 0:
                ligne_propre = ligne_propre[idx:].strip()

        # Nettoyage des annotations de rang ("- 3ᵉ année", "- 2nd year")
        ligne_propre = re.sub(r"\s*-\s*\d[eèème°ᵉ]+\s*ann[eé]e.*$", "", ligne_propre, flags=re.IGNORECASE).strip()

        etablissement = ""

        # ── Recherche de l'année dans les lignes adjacentes (si non trouvée) ──
        if annee is None:
            for j in range(i + 1, min(i + 5, n)):
                ligne_adj = lignes[j].strip()
                if not ligne_adj:
                    continue

                # Format "Depuis 2021 Université Paris Cité"
                m_dep = _RE_ANNEE_DEPUIS.search(ligne_adj)
                if m_dep:
                    annee = int(m_dep.group(1))
                    etab_brut = m_dep.group(2).strip()
                    etablissement = _RE_NETTOYER_ETAB.sub("", etab_brut).strip()
                    break

                # Format "De 2019 à 2020 Lycée Hatorah"
                m_int = _RE_ANNEE_INTERVALLE_FIN.search(ligne_adj)
                if m_int:
                    annee = int(m_int.group(1))
                    # group(2) capture le texte APRÈS la plage de dates (institution)
                    # avant capture le texte AVANT (peut contenir un marqueur de section)
                    apres = m_int.group(2).strip()
                    avant = ligne_adj[:m_int.start()].strip()
                    etab_brut = apres if apres else avant
                    etablissement = _RE_NETTOYER_ETAB.sub("", etab_brut).strip()
                    break

                # Année seule en début ou fin de ligne (évite les lignes de description)
                m_bare = _RE_ANNEE_BARE.search(ligne_adj)
                if m_bare:
                    # Filtre : ignorer les lignes longues (descriptions de poste/projet)
                    if len(ligne_adj) < 60 and not ligne_adj.startswith("•"):
                        annee = int(m_bare.group(1))
                        break

        # ── Séparation intitulé — établissement ──────────────────────────────
        parties = _RE_SEPARATEUR_POSTE.split(ligne_propre, maxsplit=1)
        intitule = parties[0].strip()
        if len(parties) > 1 and not etablissement:
            etablissement = parties[1].strip()

        if intitule and mots_cles_diplome.search(intitule):
            formations.append(Formation(
                intitule=intitule,
                etablissement=etablissement,
                annee_fin=annee,
            ))
        i += 1

    return formations


# ── Fonction principale ───────────────────────────────────────────────────────

def extraire_entites(texte: str, source_fichier: str = "") -> ProfilCandidat:
    """Extrait les entités structurées d'un texte de CV et retourne un ProfilCandidat.

    Combine SpaCy (NER pour les noms de personnes), regex (email, téléphone,
    dates, langues) et analyse de sections (expériences, formations, compétences).

    Args:
        texte: Texte brut extrait du CV (sortie de la Phase 1).
        source_fichier: Nom du fichier d'origine (pour traçabilité).

    Returns:
        ProfilCandidat structuré avec toutes les entités détectées.
    """
    if not texte or not texte.strip():
        logger.warning("Texte vide reçu pour : %s", source_fichier)
        return ProfilCandidat(texte_brut=texte, source_fichier=source_fichier)

    nlp = _charger_modele()
    logger.info("Analyse NER : %s (%d chars)", source_fichier or "texte", len(texte))

    # ── 1. Champs simples par regex ───────────────────────────────────────────
    email = _extraire_email(texte)
    telephone = _extraire_telephone(texte)
    competences = _extraire_competences(texte)

    # ── 2. Découpage en sections ──────────────────────────────────────────────
    sections = _decouper_sections(texte)

    # ── 3. Nom via SpaCy (sur l'en-tête) ─────────────────────────────────────
    nom = _extraire_nom_spacy(texte, nlp)

    # ── 4. Lieu de résidence ──────────────────────────────────────────────────
    lieu = _extraire_lieu_entete(texte)

    # ── 5. Expériences ────────────────────────────────────────────────────────
    texte_exp = sections.get("experience", "")
    experiences = _extraire_experiences(texte_exp) if texte_exp else []

    # ── 6. Formations ─────────────────────────────────────────────────────────
    texte_form = sections.get("formation", "")
    if not texte_form:
        # Repli : aucune section "FORMATION" détectée (CV avec en-tête non standard
        # ou mise en page 2 colonnes où le marqueur de section est sur la même ligne
        # qu'un autre élément). On cherche dans le texte complet.
        texte_form = texte
    formations = _extraire_formations(texte_form)

    # ── 7. Langues ────────────────────────────────────────────────────────────
    # On cherche dans la section langues ET dans tout le texte (filets de sécurité)
    texte_langues = sections.get("langue", sections.get("certification", "")) + "\n" + texte
    langues = _extraire_langues(texte_langues)

    profil = ProfilCandidat(
        nom=nom,
        email=email,
        telephone=telephone,
        lieu=lieu,
        competences=competences,
        formations=formations,
        experiences=experiences,
        langues=langues,
        texte_brut=texte,
        source_fichier=source_fichier,
    )

    logger.info(
        "Profil extrait — nom: %s | %d compétences | %d exp. | %d formations | %d langues",
        profil.nom or "(non détecté)",
        len(profil.competences),
        len(profil.experiences),
        len(profil.formations),
        len(profil.langues),
    )
    return profil
