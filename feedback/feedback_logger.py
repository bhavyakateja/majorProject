"""
Feedback Logger
Logs user feedback for model improvement
"""

import json
import os
from datetime import datetime
from typing import Dict, List
import csv
from pathlib import Path


class FeedbackLogger:
    """
    Logs and manages user feedback
    """
    
    def __init__(self, log_dir: str = "logs/feedback"):
        """
        Initialize feedback logger
        
        Args:
            log_dir: Directory to store feedback logs
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.json_log = os.path.join(log_dir, "feedback.jsonl")
        self.csv_log = os.path.join(log_dir, "feedback.csv")
        
        # Initialize CSV if it doesn't exist
        if not os.path.exists(self.csv_log):
            self._initialize_csv()
    
    def _initialize_csv(self):
        """Initialize CSV file with headers"""
        headers = [
            'timestamp', 'feedback_id', 'prediction_id', 'image_id',
            'predicted_disease', 'actual_disease', 'severity_feedback',
            'treatment_helpful', 'rating', 'comments'
        ]
        
        with open(self.csv_log, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
    
    def log_feedback(self, feedback_data: Dict) -> bool:
        """
        Log feedback entry
        
        Args:
            feedback_data: Feedback dictionary
            
        Returns:
            Success status
        """
        try:
            # Add timestamp if not present
            if 'timestamp' not in feedback_data:
                feedback_data['timestamp'] = datetime.now().isoformat()
            
            # Log to JSON Lines format
            with open(self.json_log, 'a', encoding='utf-8') as f:
                f.write(json.dumps(feedback_data) + '\n')
            
            # Log to CSV
            with open(self.csv_log, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    feedback_data.get('timestamp', ''),
                    feedback_data.get('feedback_id', ''),
                    feedback_data.get('prediction_id', ''),
                    feedback_data.get('image_id', ''),
                    feedback_data.get('predicted_disease', ''),
                    feedback_data.get('actual_disease', ''),
                    feedback_data.get('severity_feedback', ''),
                    feedback_data.get('treatment_helpful', ''),
                    feedback_data.get('rating', ''),
                    feedback_data.get('comments', '')
                ])
            
            return True
            
        except Exception as e:
            print(f"Error logging feedback: {e}")
            return False
    
    def get_all_feedback(self) -> List[Dict]:
        """
        Retrieve all feedback entries
        
        Returns:
            List of feedback dictionaries
        """
        feedback_list = []
        
        if os.path.exists(self.json_log):
            with open(self.json_log, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        feedback_list.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        continue
        
        return feedback_list
    
    def get_feedback_by_disease(self, disease: str) -> List[Dict]:
        """
        Get feedback for specific disease
        
        Args:
            disease: Disease name
            
        Returns:
            List of feedback entries
        """
        all_feedback = self.get_all_feedback()
        return [
            fb for fb in all_feedback
            if fb.get('predicted_disease') == disease
        ]
    
    def get_statistics(self) -> Dict:
        """
        Get feedback statistics
        
        Returns:
            Statistics dictionary
        """
        all_feedback = self.get_all_feedback()
        
        if not all_feedback:
            return {
                'total_feedback': 0,
                'average_rating': 0,
                'correct_predictions': 0,
                'incorrect_predictions': 0
            }
        
        total = len(all_feedback)
        ratings = [fb.get('rating', 0) for fb in all_feedback if fb.get('rating')]
        avg_rating = sum(ratings) / len(ratings) if ratings else 0
        
        correct = sum(
            1 for fb in all_feedback
            if fb.get('predicted_disease') == fb.get('actual_disease')
            and fb.get('actual_disease') is not None
        )
        
        incorrect = sum(
            1 for fb in all_feedback
            if fb.get('predicted_disease') != fb.get('actual_disease')
            and fb.get('actual_disease') is not None
        )
        
        # Disease distribution
        disease_counts = {}
        for fb in all_feedback:
            disease = fb.get('predicted_disease', 'Unknown')
            disease_counts[disease] = disease_counts.get(disease, 0) + 1
        
        # Severity feedback
        severity_feedback_counts = {}
        for fb in all_feedback:
            sev = fb.get('severity_feedback')
            if sev:
                severity_feedback_counts[sev] = severity_feedback_counts.get(sev, 0) + 1
        
        return {
            'total_feedback': total,
            'average_rating': avg_rating,
            'correct_predictions': correct,
            'incorrect_predictions': incorrect,
            'accuracy': correct / (correct + incorrect) if (correct + incorrect) > 0 else 0,
            'disease_distribution': disease_counts,
            'severity_feedback': severity_feedback_counts
        }
    
    def export_feedback(self, output_path: str, format: str = 'json') -> bool:
        """
        Export feedback to file
        
        Args:
            output_path: Output file path
            format: Export format ('json' or 'csv')
            
        Returns:
            Success status
        """
        try:
            all_feedback = self.get_all_feedback()
            
            if format == 'json':
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(all_feedback, f, indent=2)
            
            elif format == 'csv':
                if all_feedback:
                    keys = all_feedback[0].keys()
                    with open(output_path, 'w', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=keys)
                        writer.writeheader()
                        writer.writerows(all_feedback)
            
            return True
            
        except Exception as e:
            print(f"Error exporting feedback: {e}")
            return False
    
    def generate_feedback_report(self) -> str:
        """
        Generate a text report of feedback statistics
        
        Returns:
            Report string
        """
        stats = self.get_statistics()
        
        report = [
            "=" * 50,
            "FEEDBACK STATISTICS REPORT",
            "=" * 50,
            f"\nTotal Feedback Entries: {stats['total_feedback']}",
            f"Average Rating: {stats['average_rating']:.2f}/5",
            f"\nPrediction Accuracy:",
            f"  Correct: {stats['correct_predictions']}",
            f"  Incorrect: {stats['incorrect_predictions']}",
            f"  Accuracy: {stats['accuracy']*100:.1f}%",
        ]
        
        if stats['disease_distribution']:
            report.append("\nDisease Distribution:")
            for disease, count in sorted(
                stats['disease_distribution'].items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]:
                report.append(f"  {disease}: {count}")
        
        if stats['severity_feedback']:
            report.append("\nSeverity Feedback:")
            for sev, count in stats['severity_feedback'].items():
                report.append(f"  {sev}: {count}")
        
        report.append("\n" + "=" * 50)
        
        return '\n'.join(report)


if __name__ == "__main__":
    # Test feedback logger
    print("Feedback Logger Module")
    print("="*50)
    
    # Initialize logger
    logger = FeedbackLogger(log_dir="test_feedback")
    
    # Sample feedback
    sample_feedback = {
        'feedback_id': 'test-001',
        'predicted_disease': 'Tomato___Early_blight',
        'actual_disease': 'Tomato___Early_blight',
        'severity_feedback': 'Accurate',
        'treatment_helpful': True,
        'rating': 5,
        'comments': 'Very helpful!'
    }
    
    # Log feedback
    success = logger.log_feedback(sample_feedback)
    print(f"\n✓ Feedback logged: {success}")
    
    # Get statistics
    stats = logger.get_statistics()
    print(f"\nStatistics: {stats}")
    
    # Generate report
    report = logger.generate_feedback_report()
    print(f"\n{report}")
