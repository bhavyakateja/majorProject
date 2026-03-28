"""
Severity Logic for Plant Disease Assessment
Maps severity scores to actionable categories
"""

from typing import Dict, Tuple
from enum import Enum


class SeverityLevel(Enum):
    """Severity level enumeration"""
    MILD = "Mild"
    MODERATE = "Moderate"
    SEVERE = "Severe"
    CRITICAL = "Critical"


class SeverityMapper:
    """
    Maps continuous severity scores to discrete levels
    """
    
    def __init__(self):
        """Initialize severity mapper with default thresholds"""
        self.thresholds = {
            SeverityLevel.MILD: (0.0, 0.33),
            SeverityLevel.MODERATE: (0.33, 0.66),
            SeverityLevel.SEVERE: (0.66, 0.85),
            SeverityLevel.CRITICAL: (0.85, 1.0)
        }
        
        self.descriptions = {
            SeverityLevel.MILD: {
                'description': 'Early stage infection with minimal visible damage',
                'urgency': 'Low',
                'action_required': 'Monitor and apply preventive measures',
                'spread_risk': 'Low',
                'yield_impact': 'Minimal (0-10%)'
            },
            SeverityLevel.MODERATE: {
                'description': 'Noticeable infection with visible leaf damage',
                'urgency': 'Medium',
                'action_required': 'Immediate treatment recommended',
                'spread_risk': 'Medium',
                'yield_impact': 'Moderate (10-30%)'
            },
            SeverityLevel.SEVERE: {
                'description': 'Advanced infection affecting plant health significantly',
                'urgency': 'High',
                'action_required': 'Urgent treatment and isolation required',
                'spread_risk': 'High',
                'yield_impact': 'Significant (30-60%)'
            },
            SeverityLevel.CRITICAL: {
                'description': 'Severe infection with extensive damage, plant may not recover',
                'urgency': 'Critical',
                'action_required': 'Emergency measures, consider plant removal',
                'spread_risk': 'Very High',
                'yield_impact': 'Severe (60-100%)'
            }
        }
    
    def score_to_level(self, score: float) -> SeverityLevel:
        """
        Convert severity score to level
        
        Args:
            score: Severity score (0-1)
            
        Returns:
            SeverityLevel enum
        """
        for level, (low, high) in self.thresholds.items():
            if low <= score < high:
                return level
        
        # Edge case: score = 1.0
        return SeverityLevel.CRITICAL
    
    def get_severity_info(self, score: float) -> Dict:
        """
        Get comprehensive severity information
        
        Args:
            score: Severity score (0-1)
            
        Returns:
            Dictionary with severity details
        """
        level = self.score_to_level(score)
        
        info = {
            'score': score,
            'level': level.value,
            'percentage': f"{score * 100:.1f}%",
            **self.descriptions[level]
        }
        
        return info
    
    def get_color_code(self, score: float) -> str:
        """
        Get color code for severity visualization
        
        Args:
            score: Severity score (0-1)
            
        Returns:
            Hex color code
        """
        level = self.score_to_level(score)
        
        color_map = {
            SeverityLevel.MILD: '#4CAF50',      # Green
            SeverityLevel.MODERATE: '#FFC107',  # Amber
            SeverityLevel.SEVERE: '#FF9800',    # Orange
            SeverityLevel.CRITICAL: '#F44336'   # Red
        }
        
        return color_map[level]
    
    def get_emoji(self, score: float) -> str:
        """
        Get emoji representation of severity
        
        Args:
            score: Severity score (0-1)
            
        Returns:
            Emoji string
        """
        level = self.score_to_level(score)
        
        emoji_map = {
            SeverityLevel.MILD: '🟢',
            SeverityLevel.MODERATE: '🟡',
            SeverityLevel.SEVERE: '🟠',
            SeverityLevel.CRITICAL: '🔴'
        }
        
        return emoji_map[level]
    
    def compare_severity(self, score1: float, score2: float) -> Dict:
        """
        Compare two severity scores
        
        Args:
            score1: First severity score
            score2: Second severity score
            
        Returns:
            Comparison dictionary
        """
        level1 = self.score_to_level(score1)
        level2 = self.score_to_level(score2)
        
        difference = abs(score1 - score2)
        
        if score1 > score2:
            trend = "Worsening"
        elif score1 < score2:
            trend = "Improving"
        else:
            trend = "Stable"
        
        return {
            'score1': score1,
            'score2': score2,
            'level1': level1.value,
            'level2': level2.value,
            'difference': difference,
            'difference_percentage': f"{difference * 100:.1f}%",
            'trend': trend
        }
    
    def get_treatment_priority(self, score: float) -> str:
        """
        Get treatment priority based on severity
        
        Args:
            score: Severity score (0-1)
            
        Returns:
            Priority level string
        """
        level = self.score_to_level(score)
        
        priority_map = {
            SeverityLevel.MILD: 'P3 - Low Priority',
            SeverityLevel.MODERATE: 'P2 - Medium Priority',
            SeverityLevel.SEVERE: 'P1 - High Priority',
            SeverityLevel.CRITICAL: 'P0 - Emergency'
        }
        
        return priority_map[level]
    
    def estimate_recovery_time(self, score: float, with_treatment: bool = True) -> Dict:
        """
        Estimate recovery time based on severity
        
        Args:
            score: Severity score (0-1)
            with_treatment: Whether treatment is applied
            
        Returns:
            Recovery time estimation
        """
        level = self.score_to_level(score)
        
        # Days to recovery (with treatment)
        recovery_days = {
            SeverityLevel.MILD: (7, 14),
            SeverityLevel.MODERATE: (14, 21),
            SeverityLevel.SEVERE: (21, 35),
            SeverityLevel.CRITICAL: (35, 60)
        }
        
        # Without treatment, multiply by 2-3
        multiplier = 1.0 if with_treatment else 2.5
        
        min_days, max_days = recovery_days[level]
        min_days = int(min_days * multiplier)
        max_days = int(max_days * multiplier)
        
        return {
            'level': level.value,
            'with_treatment': with_treatment,
            'min_days': min_days,
            'max_days': max_days,
            'estimate': f"{min_days}-{max_days} days"
        }


def get_severity_recommendations(score: float) -> Dict:
    """
    Get severity-based recommendations
    
    Args:
        score: Severity score (0-1)
        
    Returns:
        Recommendations dictionary
    """
    mapper = SeverityMapper()
    level = mapper.score_to_level(score)
    
    recommendations = {
        SeverityLevel.MILD: {
            'monitoring_frequency': 'Weekly',
            'inspection_focus': 'New leaf growth and spreading',
            'preventive_actions': [
                'Maintain proper spacing',
                'Ensure good air circulation',
                'Remove affected leaves',
                'Apply organic fungicides'
            ],
            'cost_estimate': 'Low ($5-20)'
        },
        SeverityLevel.MODERATE: {
            'monitoring_frequency': 'Every 3-4 days',
            'inspection_focus': 'Spread to neighboring plants',
            'preventive_actions': [
                'Isolate affected plants if possible',
                'Apply systemic fungicides',
                'Increase monitoring frequency',
                'Check soil moisture levels'
            ],
            'cost_estimate': 'Medium ($20-50)'
        },
        SeverityLevel.SEVERE: {
            'monitoring_frequency': 'Daily',
            'inspection_focus': 'Plant viability and spread',
            'preventive_actions': [
                'Immediate isolation required',
                'Aggressive fungicide treatment',
                'Consider pruning severely affected parts',
                'Consult agricultural expert'
            ],
            'cost_estimate': 'High ($50-150)'
        },
        SeverityLevel.CRITICAL: {
            'monitoring_frequency': 'Twice daily',
            'inspection_focus': 'Containment and spread prevention',
            'preventive_actions': [
                'Consider plant removal',
                'Treat surrounding plants preventively',
                'Sterilize tools and equipment',
                'Professional consultation required'
            ],
            'cost_estimate': 'Very High ($150+)'
        }
    }
    
    return recommendations[level]


if __name__ == "__main__":
    # Test severity logic
    print("Severity Logic Module")
    print("="*50)
    
    mapper = SeverityMapper()
    
    # Test different severity scores
    test_scores = [0.15, 0.45, 0.75, 0.95]
    
    for score in test_scores:
        print(f"\nSeverity Score: {score}")
        
        info = mapper.get_severity_info(score)
        print(f"Level: {info['level']}")
        print(f"Description: {info['description']}")
        print(f"Urgency: {info['urgency']}")
        print(f"Color: {mapper.get_color_code(score)}")
        print(f"Priority: {mapper.get_treatment_priority(score)}")
        
        recovery = mapper.estimate_recovery_time(score, with_treatment=True)
        print(f"Recovery Time: {recovery['estimate']}")
        
        recommendations = get_severity_recommendations(score)
        print(f"Monitoring: {recommendations['monitoring_frequency']}")
