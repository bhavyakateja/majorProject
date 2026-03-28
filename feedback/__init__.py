"""
KrishiDrishti AI - Feedback Module

This module provides user feedback collection and analysis.

Components:
- feedback_logger: Feedback logging with JSON/CSV storage and analytics
"""

from .feedback_logger import FeedbackLogger

__all__ = [
    'FeedbackLogger'
]

__version__ = '1.0.0'
