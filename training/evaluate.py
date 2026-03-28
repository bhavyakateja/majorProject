"""
Evaluation script for Plant Disease ViT model
Comprehensive evaluation with metrics and visualizations
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_recall_fscore_support, roc_auc_score, roc_curve
)
import os
import json
from tqdm import tqdm
from typing import Dict, List, Tuple

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.metrics import compute_metrics


class ModelEvaluator:
    """
    Comprehensive model evaluation
    """
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        class_names: List[str],
        device: str = 'cuda',
        output_dir: str = 'evaluation_results'
    ):
        """
        Initialize evaluator
        
        Args:
            model: Trained model
            test_loader: Test data loader
            class_names: List of class names
            device: Device to run on
            output_dir: Directory to save results
        """
        self.model = model.to(device)
        self.test_loader = test_loader
        self.class_names = class_names
        self.device = device
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
    
    def evaluate(self) -> Dict:
        """
        Run complete evaluation
        
        Returns:
            Dictionary of evaluation metrics
        """
        print("Starting model evaluation...")
        
        # Get predictions
        all_preds, all_labels, all_probs, all_sev_preds, all_sev_true = self._get_predictions()
        
        # Compute metrics
        metrics = self._compute_all_metrics(
            all_labels, all_preds, all_probs,
            all_sev_true, all_sev_preds
        )
        
        # Generate visualizations
        self._plot_confusion_matrix(all_labels, all_preds)
        self._plot_per_class_metrics(all_labels, all_preds)
        self._plot_severity_analysis(all_sev_true, all_sev_preds)
        
        # Save results
        self._save_results(metrics, all_labels, all_preds)
        
        print(f"\nEvaluation complete! Results saved to {self.output_dir}")
        
        return metrics
    
    def _get_predictions(self) -> Tuple:
        """
        Get model predictions on test set
        
        Returns:
            Tuple of (predictions, labels, probabilities, severity_preds, severity_true)
        """
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        all_sev_preds = []
        all_sev_true = []
        
        print("Generating predictions...")
        with torch.no_grad():
            for images, labels, severities in tqdm(self.test_loader):
                images = images.to(self.device)
                
                # Forward pass
                disease_logits, severity_scores = self.model(images)
                
                # Get predictions
                probs = torch.softmax(disease_logits, dim=1)
                _, predicted = disease_logits.max(1)
                
                # Store results
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
                all_sev_preds.extend(severity_scores.cpu().numpy().flatten())
                all_sev_true.extend(severities.numpy())
        
        return (
            np.array(all_preds),
            np.array(all_labels),
            np.array(all_probs),
            np.array(all_sev_preds),
            np.array(all_sev_true)
        )
    
    def _compute_all_metrics(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        sev_true: np.ndarray,
        sev_pred: np.ndarray
    ) -> Dict:
        """Compute comprehensive metrics"""
        print("Computing metrics...")
        
        # Basic metrics
        metrics = compute_metrics(labels, predictions, sev_true, sev_pred)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, average=None, zero_division=0
        )
        
        metrics['per_class'] = {}
        for i, class_name in enumerate(self.class_names):
            if i < len(precision):
                metrics['per_class'][class_name] = {
                    'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1_score': float(f1[i]),
                    'support': int(support[i])
                }
        
        # Top-k accuracy
        for k in [3, 5]:
            if probabilities.shape[1] >= k:
                top_k_preds = np.argsort(probabilities, axis=1)[:, -k:]
                top_k_acc = np.mean([labels[i] in top_k_preds[i] for i in range(len(labels))])
                metrics[f'top_{k}_accuracy'] = float(top_k_acc)
        
        return metrics
    
    def _plot_confusion_matrix(self, labels: np.ndarray, predictions: np.ndarray):
        """Plot confusion matrix"""
        print("Plotting confusion matrix...")
        
        cm = confusion_matrix(labels, predictions)
        
        plt.figure(figsize=(20, 18))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'confusion_matrix.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Normalized confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=(20, 18))
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Percentage'}
        )
        plt.title('Normalized Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'confusion_matrix_normalized.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_per_class_metrics(self, labels: np.ndarray, predictions: np.ndarray):
        """Plot per-class precision, recall, and F1"""
        print("Plotting per-class metrics...")
        
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, average=None, zero_division=0
        )
        
        # Filter to actual classes present
        valid_classes = [i for i in range(len(self.class_names)) if i < len(precision)]
        class_names_filtered = [self.class_names[i] for i in valid_classes]
        
        x = np.arange(len(class_names_filtered))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(20, 8))
        ax.bar(x - width, precision[:len(valid_classes)], width, label='Precision', alpha=0.8)
        ax.bar(x, recall[:len(valid_classes)], width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1[:len(valid_classes)], width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Disease Class', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Per-Class Performance Metrics', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(class_names_filtered, rotation=90)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, 'per_class_metrics.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_severity_analysis(self, true_severity: np.ndarray, pred_severity: np.ndarray):
        """Plot severity prediction analysis"""
        print("Plotting severity analysis...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Scatter plot
        axes[0, 0].scatter(true_severity, pred_severity, alpha=0.5, s=10)
        axes[0, 0].plot([0, 1], [0, 1], 'r--', lw=2)
        axes[0, 0].set_xlabel('True Severity', fontsize=11)
        axes[0, 0].set_ylabel('Predicted Severity', fontsize=11)
        axes[0, 0].set_title('Severity Prediction Scatter', fontsize=12, fontweight='bold')
        axes[0, 0].grid(alpha=0.3)
        
        # Error distribution
        errors = pred_severity - true_severity
        axes[0, 1].hist(errors, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].set_xlabel('Prediction Error', fontsize=11)
        axes[0, 1].set_ylabel('Frequency', fontsize=11)
        axes[0, 1].set_title('Error Distribution', fontsize=12, fontweight='bold')
        axes[0, 1].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[0, 1].grid(alpha=0.3)
        
        # True severity distribution
        axes[1, 0].hist(true_severity, bins=30, edgecolor='black', alpha=0.7, color='green')
        axes[1, 0].set_xlabel('True Severity', fontsize=11)
        axes[1, 0].set_ylabel('Frequency', fontsize=11)
        axes[1, 0].set_title('True Severity Distribution', fontsize=12, fontweight='bold')
        axes[1, 0].grid(alpha=0.3)
        
        # Predicted severity distribution
        axes[1, 1].hist(pred_severity, bins=30, edgecolor='black', alpha=0.7, color='blue')
        axes[1, 1].set_xlabel('Predicted Severity', fontsize=11)
        axes[1, 1].set_ylabel('Frequency', fontsize=11)
        axes[1, 1].set_title('Predicted Severity Distribution', fontsize=12, fontweight='bold')
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, 'severity_analysis.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _save_results(self, metrics: Dict, labels: np.ndarray, predictions: np.ndarray):
        """Save evaluation results"""
        print("Saving results...")
        
        # Save metrics to JSON
        metrics_path = os.path.join(self.output_dir, 'evaluation_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        
        # Save classification report
        report = classification_report(
            labels,
            predictions,
            target_names=self.class_names,
            zero_division=0
        )
        
        report_path = os.path.join(self.output_dir, 'classification_report.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"\nClassification Report:\n{report}")


def load_model_and_evaluate(
    model_path: str,
    test_loader: DataLoader,
    class_names: List[str],
    model_config: Dict,
    device: str = 'cuda'
) -> Dict:
    """
    Load trained model and evaluate
    
    Args:
        model_path: Path to saved model
        test_loader: Test data loader
        class_names: List of class names
        model_config: Model configuration
        device: Device to run on
        
    Returns:
        Evaluation metrics
    """
    from models.vit_model import create_model
    
    # Load model
    model = create_model(
        num_classes=model_config['num_classes'],
        dropout_rate=model_config.get('dropout_rate', 0.1)
    )
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    evaluator = ModelEvaluator(model, test_loader, class_names, device)
    metrics = evaluator.evaluate()
    
    return metrics


if __name__ == "__main__":

    from utils.config import Config
    from training.dataset import create_dataloaders
    from models.vit_model import create_model

    config = Config()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading dataset...")

    train_loader, val_loader, test_loader, metadata = create_dataloaders(
        train_dir="data/train",
        val_dir="data/val",
        test_dir="data/test",
        batch_size=32,
        num_workers=2,
        image_size=config.image_size,
        augment_train=False
    )

    class_names = list(metadata["class_to_idx"].keys())

    print("Loading trained model...")

    model = create_model(
        model_name=config.model_name,
        num_classes=len(class_names),
        pretrained=False
    )

    checkpoint = torch.load("checkpoints/best_model.pth", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    evaluator = ModelEvaluator(
        model=model,
        test_loader=test_loader,
        class_names=class_names,
        device=device
    )

    results = evaluator.evaluate()

    print("\nEvaluation Finished")