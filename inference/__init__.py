"""
KrishiDrishti AI - Inference Engine Module

This module provides the complete inference pipeline including prediction,
severity analysis, and treatment recommendations.

Components:
- predictor: PlantDiseasePredictor with TTA support
- severity_logic: Severity mapping and categorization
- treatment_engine: Rule-based treatment recommendation system
"""

from .predictor import PlantDiseasePredictor
from .severity_logic import SeverityMapper
from .treatment_engine import TreatmentEngine

__all__ = [
    'PlantDiseasePredictor',
    'SeverityMapper',
    'TreatmentEngine'
]

__version__ = '1.0.0'
