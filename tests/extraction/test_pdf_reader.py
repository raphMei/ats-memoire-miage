"""
Tests unitaires pour src/extraction/pdf_reader.py.

Cas couverts :
  - Extraction réussie sur un PDF natif réel
  - Fichier inexistant → FileNotFoundError
  - Fichier non-PDF → ErreurExtraction
  - PDF sans page de texte (simulé par mock)
  - Comportement du seuil de bascule OCR (mock)
  - Résultat non vide sur chaque CV de démonstration
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ajout du répertoire racine au path pour les imports relatifs
sys.path.insert(0, str(Path(__file__).parents[2]))

from config import DOSSIER_CVS, SEUIL_CHARS_PAGE_NATIVE
from src.extraction.pdf_reader import ErreurExtraction, extraire_texte


# ── Helpers ───────────────────────────────────────────────────────────────────

def cv_disponibles() -> list[Path]:
    """Retourne la liste des PDF présents dans data/cvs/."""
    return sorted(DOSSIER_CVS.glob("*.pdf"))


# ── Tests sur fichiers réels ───────────────────────────────────────────────────

class TestExtractionFichiersReels:
    """Tests nécessitant les CV fictifs placés dans data/cvs/."""

    @pytest.mark.skipif(not cv_disponibles(), reason="Aucun CV dans data/cvs/")
    def test_extraction_retourne_chaine_non_vide(self):
        """Chaque PDF de démonstration doit produire du texte."""
        for chemin in cv_disponibles():
            texte = extraire_texte(chemin)
            assert isinstance(texte, str), f"{chemin.name} : résultat non str"
            assert len(texte) > 50, f"{chemin.name} : texte trop court ({len(texte)} chars)"

    @pytest.mark.skipif(not cv_disponibles(), reason="Aucun CV dans data/cvs/")
    def test_extraction_premier_cv(self):
        """Le premier CV doit contenir au moins un mot reconnaissable."""
        cvs = cv_disponibles()
        texte = extraire_texte(cvs[0])
        # Au moins un token alphabétique de longueur > 2
        mots = [m for m in texte.split() if m.isalpha() and len(m) > 2]
        assert len(mots) > 5, f"Trop peu de mots extraits : {mots[:10]}"

    @pytest.mark.skipif(len(cv_disponibles()) < 2, reason="Moins de 2 CV disponibles")
    def test_cv_differents_produisent_textes_differents(self):
        """Deux CV distincts ne doivent pas produire exactement le même texte."""
        cvs = cv_disponibles()
        texte1 = extraire_texte(cvs[0])
        texte2 = extraire_texte(cvs[1])
        assert texte1 != texte2


# ── Tests sur erreurs ─────────────────────────────────────────────────────────

class TestGestionErreurs:
    """Tests des cas d'erreur sans dépendance aux fichiers réels."""

    def test_fichier_inexistant_leve_file_not_found(self, tmp_path: Path):
        """Un chemin inexistant doit lever FileNotFoundError."""
        chemin_fantome = tmp_path / "fantome.pdf"
        with pytest.raises(FileNotFoundError, match="Fichier introuvable"):
            extraire_texte(chemin_fantome)

    def test_fichier_non_pdf_leve_erreur_extraction(self, tmp_path: Path):
        """Un fichier .txt doit lever ErreurExtraction."""
        fichier_txt = tmp_path / "cv.txt"
        fichier_txt.write_text("Ceci n'est pas un PDF.")
        with pytest.raises(ErreurExtraction, match="n'est pas un PDF"):
            extraire_texte(fichier_txt)

    def test_pdf_vide_leve_erreur_extraction(self, tmp_path: Path):
        """Un fichier .pdf vide (0 octet) doit lever ErreurExtraction."""
        pdf_vide = tmp_path / "vide.pdf"
        pdf_vide.write_bytes(b"")
        with pytest.raises(ErreurExtraction):
            extraire_texte(pdf_vide)


# ── Tests avec mocks (logique interne) ────────────────────────────────────────

class TestLogiqueBasculeOCR:
    """Vérifie la logique de bascule native → OCR sans dépendance aux PDF réels."""

    def _page_mock(self, texte_natif: str) -> MagicMock:
        """Construit un mock de page pdfplumber."""
        page = MagicMock()
        page.extract_text.return_value = texte_natif
        # to_image().original doit retourner une image PIL minimale
        from PIL import Image
        img = Image.new("RGB", (100, 100), color="white")
        page.to_image.return_value.original = img
        return page

    def test_page_riche_utilise_extraction_native(self, tmp_path: Path):
        """Une page avec assez de texte natif ne doit pas appeler pytesseract."""
        texte_riche = "A" * (SEUIL_CHARS_PAGE_NATIVE + 50)
        pdf_fictif = tmp_path / "riche.pdf"
        pdf_fictif.write_bytes(b"%PDF-1.4")  # contenu minimal pour pdfplumber.open

        page_mock = self._page_mock(texte_riche)

        with patch("pdfplumber.open") as mock_open:
            ctx = mock_open.return_value.__enter__.return_value
            ctx.pages = [page_mock]

            with patch("pytesseract.image_to_string") as mock_ocr:
                texte = extraire_texte(pdf_fictif)
                mock_ocr.assert_not_called()

        assert texte == texte_riche.strip()

    def test_page_pauvre_bascule_sur_ocr(self, tmp_path: Path):
        """Une page avec peu de texte natif doit déclencher l'OCR."""
        texte_pauvre = "ab"  # < SEUIL_CHARS_PAGE_NATIVE
        texte_ocr_attendu = "Texte reconnu par OCR " * 5
        pdf_fictif = tmp_path / "scan.pdf"
        pdf_fictif.write_bytes(b"%PDF-1.4")

        page_mock = self._page_mock(texte_pauvre)

        with patch("pdfplumber.open") as mock_open:
            ctx = mock_open.return_value.__enter__.return_value
            ctx.pages = [page_mock]

            with patch("pytesseract.image_to_string", return_value=texte_ocr_attendu):
                texte = extraire_texte(pdf_fictif)

        assert texte == texte_ocr_attendu.strip()

    def test_path_accepte_chaine(self, tmp_path: Path):
        """extraire_texte doit accepter une str en plus d'un Path."""
        pdf_fictif = tmp_path / "cv.pdf"
        pdf_fictif.write_bytes(b"%PDF-1.4")
        texte_page = "Contenu suffisant pour dépasser le seuil minimal requis ici."

        with patch("pdfplumber.open") as mock_open:
            ctx = mock_open.return_value.__enter__.return_value
            page_mock = self._page_mock(texte_page)
            ctx.pages = [page_mock]
            # Doit fonctionner sans lever TypeError
            texte = extraire_texte(str(pdf_fictif))

        assert isinstance(texte, str)
