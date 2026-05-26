"""
Structures de données représentant un profil candidat extrait d'un CV.

Les dataclasses sont sérialisables en JSON via la méthode `to_dict()`
pour la persistance entre phases du pipeline.
"""

from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Optional
import json


@dataclass
class Experience:
    """Représente une expérience professionnelle extraite d'un CV.

    Attributes:
        titre_poste: Intitulé du poste occupé.
        entreprise: Nom de l'entreprise ou de l'organisation.
        lieu: Ville ou région du poste.
        date_debut: Date de début (None si non détectée).
        date_fin: Date de fin (None si poste en cours ou non détecté).
        en_cours: True si le poste est toujours occupé.
        description: Texte brut des missions / responsabilités.
    """
    titre_poste: str
    entreprise: str
    lieu: str = ""
    date_debut: Optional[date] = None
    date_fin: Optional[date] = None
    en_cours: bool = False
    description: str = ""

    def duree_mois(self) -> Optional[int]:
        """Calcule la durée de l'expérience en mois.

        Returns:
            Nombre entier de mois, ou None si les dates sont absentes.
        """
        fin = date.today() if self.en_cours else self.date_fin
        if self.date_debut is None or fin is None:
            return None
        delta_mois = (fin.year - self.date_debut.year) * 12 + (fin.month - self.date_debut.month)
        return max(0, delta_mois)


@dataclass
class Formation:
    """Représente un diplôme ou une formation extraite d'un CV.

    Attributes:
        intitule: Nom du diplôme ou de la formation.
        etablissement: Nom de l'établissement d'enseignement.
        annee_fin: Année d'obtention ou de fin de formation.
    """
    intitule: str
    etablissement: str = ""
    annee_fin: Optional[int] = None


@dataclass
class ProfilCandidat:
    """Profil structuré d'un candidat extrait par le pipeline NER.

    Attributes:
        nom: Nom complet du candidat.
        email: Adresse e-mail.
        telephone: Numéro de téléphone normalisé.
        lieu: Ville ou région de résidence.
        competences: Liste des compétences techniques identifiées.
        formations: Liste des formations et diplômes.
        experiences: Liste des expériences professionnelles.
        langues: Dictionnaire langue → niveau (ex. {"anglais": "C2"}).
        texte_brut: Texte original du CV (conservé pour le matching).
        source_fichier: Nom du fichier CV d'origine.
    """
    nom: str = ""
    email: str = ""
    telephone: str = ""
    lieu: str = ""
    competences: list[str] = field(default_factory=list)
    formations: list[Formation] = field(default_factory=list)
    experiences: list[Experience] = field(default_factory=list)
    langues: dict[str, str] = field(default_factory=dict)
    texte_brut: str = ""
    source_fichier: str = ""

    def experience_totale_mois(self) -> int:
        """Retourne la somme brute des durées d'expérience en mois.

        Note: les chevauchements de périodes ne sont PAS déduits ici.
        Utilisez `calcul_experience.calculer_experience_mois()` en Phase 3
        pour un calcul correct avec fusion d'intervalles.

        Returns:
            Somme des durées en mois (hors déduplication des chevauchements).
        """
        return sum(e.duree_mois() or 0 for e in self.experiences)

    def to_dict(self) -> dict:
        """Sérialise le profil en dictionnaire JSON-compatible.

        Returns:
            Dictionnaire avec dates converties en chaînes ISO 8601.
        """
        def convertir(obj):
            if isinstance(obj, date):
                return obj.isoformat()
            return obj

        d = asdict(self)
        # Conversion récursive des objets date
        for exp in d.get("experiences", []):
            for cle in ("date_debut", "date_fin"):
                if isinstance(exp.get(cle), date):
                    exp[cle] = exp[cle].isoformat()
        return d

    def to_json(self, indent: int = 2) -> str:
        """Sérialise le profil en chaîne JSON.

        Args:
            indent: Indentation pour la lisibilité.

        Returns:
            Chaîne JSON représentant le profil.
        """
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: dict) -> "ProfilCandidat":
        """Recrée un ProfilCandidat depuis un dictionnaire (désérialisation JSON).

        Args:
            data: Dictionnaire produit par `to_dict()`.

        Returns:
            Instance de ProfilCandidat reconstituée.
        """
        from datetime import date as _date

        def parse_date(val: Optional[str]) -> Optional[_date]:
            if val is None:
                return None
            try:
                return _date.fromisoformat(val)
            except (ValueError, TypeError):
                return None

        experiences = [
            Experience(
                titre_poste=e.get("titre_poste", ""),
                entreprise=e.get("entreprise", ""),
                lieu=e.get("lieu", ""),
                date_debut=parse_date(e.get("date_debut")),
                date_fin=parse_date(e.get("date_fin")),
                en_cours=e.get("en_cours", False),
                description=e.get("description", ""),
            )
            for e in data.get("experiences", [])
        ]
        formations = [
            Formation(
                intitule=f.get("intitule", ""),
                etablissement=f.get("etablissement", ""),
                annee_fin=f.get("annee_fin"),
            )
            for f in data.get("formations", [])
        ]
        return cls(
            nom=data.get("nom", ""),
            email=data.get("email", ""),
            telephone=data.get("telephone", ""),
            lieu=data.get("lieu", ""),
            competences=data.get("competences", []),
            formations=formations,
            experiences=experiences,
            langues=data.get("langues", {}),
            texte_brut=data.get("texte_brut", ""),
            source_fichier=data.get("source_fichier", ""),
        )
