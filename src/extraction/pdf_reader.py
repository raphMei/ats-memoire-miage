"""
Module d'extraction de texte depuis des fichiers PDF.

Stratégie à deux niveaux :
1. Extraction native via pdfplumber (texte sélectionnable)
2. OCR via pytesseract si la page contient moins de SEUIL_CHARS_PAGE_NATIVE caractères
"""

import logging
from pathlib import Path

import pdfplumber
from pdfplumber.utils.exceptions import PdfminerException
from PIL import Image

from config import OCR_DPI, OCR_LANGUES, SEUIL_CHARS_PAGE_NATIVE

logger = logging.getLogger(__name__)


class ErreurExtraction(Exception):
    """Levée quand l'extraction échoue de façon irrémédiable."""


def _extraire_page_native(page: "pdfplumber.page.Page") -> str:
    """Extrait le texte d'une page pdfplumber par voie native.

    Args:
        page: Objet page pdfplumber.

    Returns:
        Texte extrait, chaîne vide si rien n'est trouvé.
    """
    texte = page.extract_text()
    return texte.strip() if texte else ""


def _extraire_page_ocr(page: "pdfplumber.page.Page") -> str:
    """Extrait le texte d'une page via OCR (pytesseract).

    Convertit la page en image raster à OCR_DPI puis applique Tesseract.

    Args:
        page: Objet page pdfplumber.

    Returns:
        Texte reconnu par OCR, chaîne vide en cas d'échec.

    Raises:
        ErreurExtraction: Si pytesseract n'est pas installé sur le système.
    """
    try:
        import pytesseract
    except ImportError as exc:
        raise ErreurExtraction(
            "pytesseract n'est pas installé. Installez-le avec : pip install pytesseract"
        ) from exc

    try:
        # Résolution élevée pour améliorer la qualité OCR
        image: Image.Image = page.to_image(resolution=OCR_DPI).original
        texte: str = pytesseract.image_to_string(image, lang=OCR_LANGUES)
        return texte.strip()
    except Exception as exc:  # pytesseract.TesseractNotFoundError ou autre
        logger.warning("OCR indisponible pour cette page : %s", exc)
        return ""


def extraire_texte(chemin_cv: Path) -> str:
    """Extrait le contenu textuel d'un CV au format PDF.

    Tente d'abord l'extraction native (pdfplumber). Si une page produit moins
    de SEUIL_CHARS_PAGE_NATIVE caractères, bascule automatiquement sur l'OCR
    (pytesseract à OCR_DPI DPI, langues OCR_LANGUES).

    Args:
        chemin_cv: Chemin absolu ou relatif vers le fichier PDF.

    Returns:
        Texte complet extrait du PDF, pages séparées par deux sauts de ligne.

    Raises:
        FileNotFoundError: Si le fichier n'existe pas à l'emplacement indiqué.
        ErreurExtraction: Si le fichier est corrompu ou non lisible.
    """
    chemin_cv = Path(chemin_cv)

    if not chemin_cv.exists():
        raise FileNotFoundError(f"Fichier introuvable : {chemin_cv}")

    if not chemin_cv.suffix.lower() == ".pdf":
        raise ErreurExtraction(f"Le fichier n'est pas un PDF : {chemin_cv.name}")

    logger.info("Extraction de : %s", chemin_cv.name)

    try:
        with pdfplumber.open(chemin_cv) as pdf:
            if len(pdf.pages) == 0:
                raise ErreurExtraction(f"Le PDF ne contient aucune page : {chemin_cv.name}")

            pages_texte: list[str] = []

            for numero, page in enumerate(pdf.pages, start=1):
                texte_natif = _extraire_page_native(page)

                if len(texte_natif) >= SEUIL_CHARS_PAGE_NATIVE:
                    logger.debug("Page %d — extraction native (%d chars)", numero, len(texte_natif))
                    pages_texte.append(texte_natif)
                else:
                    logger.info(
                        "Page %d — texte natif insuffisant (%d chars), bascule OCR",
                        numero,
                        len(texte_natif),
                    )
                    texte_ocr = _extraire_page_ocr(page)
                    # On garde le meilleur des deux
                    meilleur = texte_ocr if len(texte_ocr) > len(texte_natif) else texte_natif
                    pages_texte.append(meilleur)

            resultat = "\n\n".join(pages_texte).strip()
            logger.info(
                "Extraction terminée : %s (%d pages, %d caractères)",
                chemin_cv.name,
                len(pdf.pages),
                len(resultat),
            )
            return resultat

    except PdfminerException as exc:
        raise ErreurExtraction(f"PDF corrompu ou invalide ({chemin_cv.name}) : {exc}") from exc
    except Exception as exc:
        # Ne pas masquer les erreurs déjà typées (FileNotFoundError, ErreurExtraction)
        if isinstance(exc, (FileNotFoundError, ErreurExtraction)):
            raise
        raise ErreurExtraction(
            f"Erreur inattendue lors de l'extraction de {chemin_cv.name} : {exc}"
        ) from exc
