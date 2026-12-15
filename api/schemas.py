# -*- coding: utf-8 -*-
"""
schemas.py - Contrat de l'API et passage 12 champs -> 54 colonnes
=================================================================
Le client envoie 12 champs lisibles :
  10 mesures numeriques + wilderness_area (1 a 4) + soil_type (1 a 40)
L'API reconstruit les 54 colonnes one-hot attendues par le modele,
dans le MEME ordre qu'a l'entrainement (ordre de sklearn.fetch_covtype).

Attention : la doc UCI numerote les sols de 1 a 40, sklearn de 0 a 39
(Soil_Type_0 ... Soil_Type_39). La conversion "- 1" est faite ici, et seulement ici.
"""

from typing import Dict

from pydantic import BaseModel, Field

NUMERIC = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]
WILDERNESS = [f"Wilderness_Area_{i}" for i in range(4)]
SOILS = [f"Soil_Type_{i}" for i in range(40)]
FEATURES = NUMERIC + WILDERNESS + SOILS          # les 54 colonnes, ordre sklearn

# Classe -> (nom anglais, nom francais)
CLASS_LABELS = {
    1: ("Spruce/Fir", "Épicéa / sapin"),
    2: ("Lodgepole Pine", "Pin tordu"),
    3: ("Ponderosa Pine", "Pin ponderosa"),
    4: ("Cottonwood/Willow", "Peuplier / saule"),
    5: ("Aspen", "Tremble"),
    6: ("Douglas-fir", "Douglas"),
    7: ("Krummholz", "Krummholz"),
}
WILDERNESS_NAMES = {1: "Rawah", 2: "Neota", 3: "Comanche Peak", 4: "Cache la Poudre"}


# TODO 1 : schema d'entree (bornes un peu plus larges que les valeurs du dataset)
class CoverFeatures(BaseModel):
    Elevation: float = Field(..., ge=1500, le=4500, description="Altitude (m)")
    Aspect: float = Field(..., ge=0, le=360, description="Orientation (degres, boussole)")
    Slope: float = Field(..., ge=0, le=90, description="Pente (degres)")
    Horizontal_Distance_To_Hydrology: float = Field(..., ge=0, le=2000, description="Distance au point d'eau (m)")
    Vertical_Distance_To_Hydrology: float = Field(..., ge=-500, le=1000, description="Denivele jusqu'a l'eau (m)")
    Horizontal_Distance_To_Roadways: float = Field(..., ge=0, le=8000, description="Distance a la route (m)")
    Hillshade_9am: float = Field(..., ge=0, le=255, description="Ombrage a 9 h (0-255)")
    Hillshade_Noon: float = Field(..., ge=0, le=255, description="Ombrage a midi (0-255)")
    Hillshade_3pm: float = Field(..., ge=0, le=255, description="Ombrage a 15 h (0-255)")
    Horizontal_Distance_To_Fire_Points: float = Field(..., ge=0, le=8000, description="Distance aux departs de feu (m)")
    wilderness_area: int = Field(..., ge=1, le=4, description="1 Rawah, 2 Neota, 3 Comanche Peak, 4 Cache la Poudre")
    soil_type: int = Field(..., ge=1, le=40, description="Type de sol, numerotation UCI (1 a 40)")

    model_config = {"json_schema_extra": {"examples": [{
        "Elevation": 2596, "Aspect": 51, "Slope": 3,
        "Horizontal_Distance_To_Hydrology": 258, "Vertical_Distance_To_Hydrology": 0,
        "Horizontal_Distance_To_Roadways": 510, "Hillshade_9am": 221, "Hillshade_Noon": 232,
        "Hillshade_3pm": 148, "Horizontal_Distance_To_Fire_Points": 6279,
        "wilderness_area": 1, "soil_type": 29,
    }]}}

    def to_model_row(self) -> dict:
        """12 champs -> dict de 54 colonnes (one-hot). A passer dans pd.DataFrame(...)[FEATURES]."""
        row = {c: getattr(self, c) for c in NUMERIC}
        row.update({f"Wilderness_Area_{i}": int(i == self.wilderness_area - 1) for i in range(4)})
        row.update({f"Soil_Type_{i}": int(i == self.soil_type - 1) for i in range(40)})
        return row

    def to_monitoring_row(self) -> dict:
        """12 colonnes 'decodees' utilisees pour le log et la detection de derive."""
        row = {c: getattr(self, c) for c in NUMERIC}
        row.update({"Wilderness_Area": self.wilderness_area, "Soil_Type": self.soil_type})
        return row


class PredictionResponse(BaseModel):
    cover_type: int = Field(..., description="Classe predite (1 a 7)")
    label: str = Field(..., description="Nom anglais du type de foret")
    label_fr: str = Field(..., description="Nom francais du type de foret")
    confidence: float = Field(..., description="Probabilite de la classe predite")
    probabilities: Dict[str, float] = Field(..., description="Probabilite de chaque classe")
    model_version: str