"""
Treatment Recommendation Engine
Rule-based treatment recommendations for plant diseases
"""

from typing import Dict, List
from dataclasses import dataclass


@dataclass
class TreatmentRecommendation:
    """Treatment recommendation data class"""
    disease: str
    severity: str
    treatment: str
    application_method: str
    frequency: str
    duration: str
    precautions: List[str]
    alternative_treatments: List[str]
    cost_estimate: str


class TreatmentEngine:
    """
    Rule-based engine for treatment recommendations
    """
    
    def __init__(self):
        """Initialize treatment engine with disease database"""
        self.treatment_database = self._build_treatment_database()
    
    def _build_treatment_database(self) -> Dict:
        """
        Build comprehensive treatment database
        
        Returns:
            Dictionary mapping diseases to severity-based treatments
        """
        database = {
            # Tomato Diseases
            "Tomato___Early_blight": {
                "Mild": {
                    "treatment": "Remove infected leaves and apply neem oil spray",
                    "application": "Spray on affected areas, avoiding flowers",
                    "frequency": "Once every 7 days",
                    "duration": "2-3 weeks",
                    "precautions": ["Avoid overhead watering", "Improve air circulation"],
                    "alternatives": ["Copper-based fungicide", "Baking soda solution"],
                    "cost": "$10-20"
                },
                "Moderate": {
                    "treatment": "Apply copper fungicide (Copper oxychloride 50% WP @ 2g/L)",
                    "application": "Foliar spray covering entire plant",
                    "frequency": "Every 7-10 days",
                    "duration": "3-4 weeks",
                    "precautions": ["Wear protective gear", "Do not spray during flowering"],
                    "alternatives": ["Mancozeb fungicide", "Chlorothalonil"],
                    "cost": "$25-40"
                },
                "Severe": {
                    "treatment": "Systemic fungicide: Azoxystrobin + Difenoconazole",
                    "application": "Thorough foliar spray + soil drench",
                    "frequency": "Every 5-7 days",
                    "duration": "4-6 weeks",
                    "precautions": ["Remove severely infected leaves", "Isolate plant", "Sterilize tools"],
                    "alternatives": ["Carbendazim", "Propiconazole"],
                    "cost": "$50-80"
                }
            },
            
            "Tomato___Late_blight": {
                "Mild": {
                    "treatment": "Copper-based fungicide application",
                    "application": "Preventive foliar spray",
                    "frequency": "Every 5-7 days",
                    "duration": "Until symptoms disappear",
                    "precautions": ["Act quickly as disease spreads fast", "Remove infected parts"],
                    "alternatives": ["Bordeaux mixture", "Organic copper spray"],
                    "cost": "$15-25"
                },
                "Moderate": {
                    "treatment": "Mandipropamid or Cymoxanil-based fungicide",
                    "application": "Complete plant coverage",
                    "frequency": "Every 5 days",
                    "duration": "3-5 weeks",
                    "precautions": ["Destroy infected leaves", "Avoid overhead irrigation", "Monitor daily"],
                    "alternatives": ["Metalaxyl", "Dimethomorph"],
                    "cost": "$40-60"
                },
                "Severe": {
                    "treatment": "Emergency protocol: Remove and destroy infected plants",
                    "application": "Treat surrounding plants with systemic fungicide",
                    "frequency": "Immediate action + preventive spraying every 3-4 days",
                    "duration": "6-8 weeks for field",
                    "precautions": ["Quarantine area", "Do not compost infected material", "Disinfect all tools"],
                    "alternatives": ["Professional consultation required"],
                    "cost": "$100-200+"
                }
            },
            
            "Tomato___Leaf_Mold": {
                "Mild": {
                    "treatment": "Improve ventilation and reduce humidity. Apply neem oil",
                    "application": "Foliar spray, focus on undersides of leaves",
                    "frequency": "Every 7 days",
                    "duration": "2-3 weeks",
                    "precautions": ["Increase plant spacing", "Prune lower leaves"],
                    "alternatives": ["Sulfur-based fungicide", "Potassium bicarbonate"],
                    "cost": "$10-20"
                },
                "Moderate": {
                    "treatment": "Chlorothalonil or Mancozeb fungicide",
                    "application": "Thorough foliar application",
                    "frequency": "Every 7-10 days",
                    "duration": "3-4 weeks",
                    "precautions": ["Reduce humidity", "Water at base only"],
                    "alternatives": ["Copper fungicide", "Biological controls (Bacillus)"],
                    "cost": "$25-45"
                },
                "Severe": {
                    "treatment": "Systemic fungicide (Triazole-based) + environmental control",
                    "application": "Complete coverage + greenhouse management",
                    "frequency": "Every 5-7 days",
                    "duration": "4-6 weeks",
                    "precautions": ["Install dehumidifier", "Increase air flow", "Remove infected leaves"],
                    "alternatives": ["Myclobutanil", "Tebuconazole"],
                    "cost": "$60-100"
                }
            },
            
            "Tomato___Bacterial_spot": {
                "Mild": {
                    "treatment": "Copper hydroxide spray",
                    "application": "Foliar spray, avoid overuse",
                    "frequency": "Every 7-10 days",
                    "duration": "2-3 weeks",
                    "precautions": ["Use disease-free seeds", "Avoid working with wet plants"],
                    "alternatives": ["Bacillus subtilis", "Streptomycin (where legal)"],
                    "cost": "$15-25"
                },
                "Moderate": {
                    "treatment": "Copper + Mancozeb combination",
                    "application": "Preventive and curative spray",
                    "frequency": "Every 5-7 days",
                    "duration": "3-5 weeks",
                    "precautions": ["Sanitize tools", "Remove infected leaves", "Mulch to prevent splash"],
                    "alternatives": ["Copper sulfate", "Biological bactericides"],
                    "cost": "$30-50"
                },
                "Severe": {
                    "treatment": "Consider replanting with resistant varieties",
                    "application": "Aggressive copper treatment + plant removal",
                    "frequency": "Every 3-5 days for remaining plants",
                    "duration": "Rest of season",
                    "precautions": ["Do not save seeds", "Sterilize all equipment", "Crop rotation"],
                    "alternatives": ["Professional consultation"],
                    "cost": "$80-150"
                }
            },
            
            # Potato Diseases
            "Potato___Early_blight": {
                "Mild": {
                    "treatment": "Organic fungicide (Neem or Copper)",
                    "application": "Foliar spray on lower leaves",
                    "frequency": "Every 7-14 days",
                    "duration": "3-4 weeks",
                    "precautions": ["Mulch around plants", "Remove infected leaves"],
                    "alternatives": ["Bacillus subtilis", "Sulfur dust"],
                    "cost": "$12-22"
                },
                "Moderate": {
                    "treatment": "Chlorothalonil or Mancozeb",
                    "application": "Complete foliar coverage",
                    "frequency": "Every 7-10 days",
                    "duration": "4-6 weeks",
                    "precautions": ["Stake plants for air flow", "Avoid overhead watering"],
                    "alternatives": ["Copper fungicide", "Azoxystrobin"],
                    "cost": "$28-45"
                },
                "Severe": {
                    "treatment": "Systemic fungicide (Azoxystrobin + Difenoconazole)",
                    "application": "Intensive spray program",
                    "frequency": "Every 5-7 days",
                    "duration": "Until harvest",
                    "precautions": ["Destroy severely affected plants", "Practice crop rotation"],
                    "alternatives": ["Boscalid + Pyraclostrobin"],
                    "cost": "$55-90"
                }
            },
            
            "Potato___Late_blight": {
                "Mild": {
                    "treatment": "Preventive copper-based fungicide",
                    "application": "Early season preventive spray",
                    "frequency": "Every 5-7 days (in wet conditions)",
                    "duration": "Throughout growing season",
                    "precautions": ["Monitor weather forecasts", "Act at first sign"],
                    "alternatives": ["Bordeaux mixture", "Organic copper"],
                    "cost": "$18-30"
                },
                "Moderate": {
                    "treatment": "Cymoxanil or Mandipropamid",
                    "application": "Full plant and soil coverage",
                    "frequency": "Every 5 days",
                    "duration": "4-6 weeks",
                    "precautions": ["Hill up soil around plants", "Remove infected foliage"],
                    "alternatives": ["Metalaxyl-M", "Fluazinam"],
                    "cost": "$45-70"
                },
                "Severe": {
                    "treatment": "Emergency: Early harvest or plant destruction",
                    "application": "Destroy infected plants, treat field",
                    "frequency": "Immediate + every 3-5 days for field",
                    "duration": "Rest of season",
                    "precautions": ["Burn or bury infected material", "Do not store infected tubers"],
                    "alternatives": ["Contact agricultural extension office"],
                    "cost": "$120-250+"
                }
            },
            
            # Generic/Healthy
            "Healthy": {
                "Mild": {
                    "treatment": "No treatment needed - Continue preventive care",
                    "application": "Regular monitoring and good practices",
                    "frequency": "Weekly inspection",
                    "duration": "Ongoing",
                    "precautions": ["Maintain proper spacing", "Ensure adequate nutrition"],
                    "alternatives": ["Preventive neem oil spray", "Compost tea"],
                    "cost": "$5-10"
                },
                "Moderate": {
                    "treatment": "No treatment needed",
                    "application": "Maintain current practices",
                    "frequency": "N/A",
                    "duration": "N/A",
                    "precautions": ["Continue monitoring"],
                    "alternatives": [],
                    "cost": "$0"
                },
                "Severe": {
                    "treatment": "No treatment needed",
                    "application": "N/A",
                    "frequency": "N/A",
                    "duration": "N/A",
                    "precautions": [],
                    "alternatives": [],
                    "cost": "$0"
                }
            }
        }
        
        # Add more diseases with similar structure
        # For brevity, using "Default" for unknown diseases
        database["Default"] = {
            "Mild": {
                "treatment": "Remove affected parts and apply organic fungicide",
                "application": "Targeted application on affected areas",
                "frequency": "Every 7 days",
                "duration": "2-3 weeks",
                "precautions": ["Monitor for spread", "Improve plant health"],
                "alternatives": ["Neem oil", "Copper spray"],
                "cost": "$12-25"
            },
            "Moderate": {
                "treatment": "Apply broad-spectrum fungicide",
                "application": "Complete plant coverage",
                "frequency": "Every 7-10 days",
                "duration": "3-4 weeks",
                "precautions": ["Isolate if possible", "Consult local expert"],
                "alternatives": ["Combination fungicides"],
                "cost": "$30-50"
            },
            "Severe": {
                "treatment": "Consult agricultural extension service",
                "application": "Professional assessment required",
                "frequency": "As recommended",
                "duration": "As recommended",
                "precautions": ["Consider plant removal", "Prevent spread"],
                "alternatives": ["Professional treatment"],
                "cost": "$50-100+"
            }
        }
        
        return database
    
    def get_treatment(
        self,
        disease: str,
        severity: str = "Moderate"
    ) -> TreatmentRecommendation:
        """
        Get treatment recommendation
        
        Args:
            disease: Disease name
            severity: Severity level (Mild, Moderate, Severe)
            
        Returns:
            TreatmentRecommendation object
        """
        # Normalize disease name
        disease_key = disease.replace(" ", "_")
        
        # Get treatment info
        if disease_key in self.treatment_database:
            treatment_info = self.treatment_database[disease_key].get(
                severity,
                self.treatment_database[disease_key].get("Moderate")
            )
        else:
            # Use default treatment
            treatment_info = self.treatment_database["Default"].get(severity)
        
        # Create recommendation object
        recommendation = TreatmentRecommendation(
            disease=disease,
            severity=severity,
            treatment=treatment_info["treatment"],
            application_method=treatment_info["application"],
            frequency=treatment_info["frequency"],
            duration=treatment_info["duration"],
            precautions=treatment_info["precautions"],
            alternative_treatments=treatment_info["alternatives"],
            cost_estimate=treatment_info["cost"]
        )
        
        return recommendation
    
    def get_preventive_measures(self, disease: str) -> Dict:
        """Get preventive measures for a disease"""
        preventive_measures = {
            "general": [
                "Maintain proper plant spacing for air circulation",
                "Water at the base of plants, avoid wetting foliage",
                "Remove and dispose of infected plant material",
                "Practice crop rotation (3-4 year cycle)",
                "Use disease-resistant varieties when available",
                "Sterilize tools between plants",
                "Mulch to prevent soil splash",
                "Monitor plants regularly for early detection"
            ],
            "fungal": [
                "Avoid overhead watering",
                "Improve air circulation",
                "Remove infected leaves promptly",
                "Apply preventive fungicides during favorable conditions"
            ],
            "bacterial": [
                "Use certified disease-free seeds/transplants",
                "Avoid working with wet plants",
                "Sanitize all tools and equipment",
                "Control insect vectors"
            ],
            "viral": [
                "Control insect vectors (aphids, whiteflies)",
                "Remove and destroy infected plants immediately",
                "Use virus-free planting material",
                "Maintain weed-free environment"
            ]
        }
        
        return preventive_measures
    
    def get_organic_alternatives(self, disease: str, severity: str) -> List[str]:
        """Get organic treatment alternatives"""
        organic_treatments = {
            "Mild": [
                "Neem oil spray (3-5 ml/L water)",
                "Baking soda solution (1 tbsp/L + few drops soap)",
                "Garlic spray (crushed garlic steeped in water)",
                "Compost tea application",
                "Milk spray (1:9 milk:water ratio)",
                "Apple cider vinegar solution"
            ],
            "Moderate": [
                "Copper-based organic fungicide",
                "Sulfur dust or spray",
                "Bacillus subtilis bio-fungicide",
                "Trichoderma-based products",
                "Potassium bicarbonate spray",
                "Essential oil blends (thyme, clove, rosemary)"
            ],
            "Severe": [
                "Combination of copper and biological agents",
                "Professional organic consultation",
                "Consider plant removal for organic certification",
                "Solarization of soil for next season"
            ]
        }
        
        return organic_treatments.get(severity, organic_treatments["Moderate"])


def get_treatment_recommendation(
    disease: str,
    severity: str,
    organic_only: bool = False
) -> Dict:
    """
    Get complete treatment recommendation
    
    Args:
        disease: Disease name
        severity: Severity level
        organic_only: Whether to include only organic options
        
    Returns:
        Complete treatment recommendation dictionary
    """
    engine = TreatmentEngine()
    
    # Get primary recommendation
    recommendation = engine.get_treatment(disease, severity)
    
    # Get additional information
    preventive = engine.get_preventive_measures(disease)
    
    result = {
        'primary_treatment': {
            'treatment': recommendation.treatment,
            'application': recommendation.application_method,
            'frequency': recommendation.frequency,
            'duration': recommendation.duration,
            'cost': recommendation.cost_estimate
        },
        'precautions': recommendation.precautions,
        'alternative_treatments': recommendation.alternative_treatments,
        'preventive_measures': preventive['general'],
        'organic_alternatives': engine.get_organic_alternatives(disease, severity) if organic_only else []
    }
    
    return result


if __name__ == "__main__":
    # Test treatment engine
    print("Treatment Engine Module")
    print("="*50)
    
    engine = TreatmentEngine()
    
    # Test cases
    test_cases = [
        ("Tomato___Early_blight", "Mild"),
        ("Tomato___Late_blight", "Severe"),
        ("Potato___Late_blight", "Moderate")
    ]
    
    for disease, severity in test_cases:
        print(f"\nDisease: {disease}")
        print(f"Severity: {severity}")
        
        recommendation = engine.get_treatment(disease, severity)
        print(f"Treatment: {recommendation.treatment}")
        print(f"Frequency: {recommendation.frequency}")
        print(f"Cost: {recommendation.cost_estimate}")
