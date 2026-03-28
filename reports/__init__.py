"""
KrishiDrishti AI - Reports Module

This module provides PDF report generation for prediction results.

Components:
- generate_pdf: Professional PDF report generation with ReportLab
"""

from .generate_pdf import generate_pdf_report

__all__ = [
    'generate_pdf_report'
]

__version__ = '1.0.0'
