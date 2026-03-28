"""
KrishiDrishti AI - Utilities Module

This module provides configuration management and metric computation utilities.

Components:
- config: Centralized configuration with validation
- metrics: Evaluation metrics for classification and regression
"""

from .config import Config
from .metrics import (
    compute_metrics,
    MetricsTracker,
    plot_confusion_matrix,
    generate_classification_report
)

__all__ = [
    'Config',
    'compute_metrics',
    'MetricsTracker',
    'plot_confusion_matrix',
    'generate_classification_report'
]

__version__ = '1.0.0'
