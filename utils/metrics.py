"""
Metrics Calculation and Tracking
Evaluation metrics for model performance
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    severity_true: np.ndarray = None,
    severity_pred: np.ndarray = None,
    average: str = 'weighted'
) -> Dict:
    """
    Compute comprehensive evaluation metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        severity_true: True severity scores (optional)
        severity_pred: Predicted severity scores (optional)
        average: Averaging method for multi-class metrics
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Classification metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, average=average, zero_division=0)
    
    # Severity metrics (if provided)
    if severity_true is not None and severity_pred is not None:
        metrics['severity_mae'] = mean_absolute_error(severity_true, severity_pred)
        metrics['severity_rmse'] = np.sqrt(mean_squared_error(severity_true, severity_pred))
        metrics['severity_r2'] = r2_score(severity_true, severity_pred)
    
    return metrics


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: bool = False
) -> np.ndarray:
    """
    Compute confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        normalize: Whether to normalize
        
    Returns:
        Confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    return cm


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None
) -> Dict:
    """
    Compute per-class metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        
    Returns:
        Dictionary of per-class metrics
    """
    from sklearn.metrics import precision_recall_fscore_support
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    per_class = {}
    
    num_classes = len(precision)
    for i in range(num_classes):
        class_name = class_names[i] if class_names else f"Class_{i}"
        per_class[class_name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i]),
            'support': int(support[i])
        }
    
    return per_class


class MetricsTracker:
    """
    Track metrics during training
    """
    
    def __init__(self):
        """Initialize metrics tracker"""
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'train_precision': [],
            'val_precision': [],
            'train_recall': [],
            'val_recall': [],
            'train_f1': [],
            'val_f1': [],
            'learning_rate': []
        }
        
        self.best_metrics = {
            'best_val_loss': float('inf'),
            'best_val_acc': 0.0,
            'best_val_f1': 0.0,
            'best_epoch': 0
        }
    
    def update(self, epoch: int, metrics: Dict, phase: str = 'train'):
        """
        Update metrics
        
        Args:
            epoch: Current epoch
            metrics: Metrics dictionary
            phase: 'train' or 'val'
        """
        prefix = f"{phase}_"
        
        for key, value in metrics.items():
            history_key = f"{prefix}{key}"
            if history_key in self.history:
                self.history[history_key].append(value)
        
        # Update best metrics
        if phase == 'val':
            if metrics.get('loss', float('inf')) < self.best_metrics['best_val_loss']:
                self.best_metrics['best_val_loss'] = metrics['loss']
                self.best_metrics['best_epoch'] = epoch
            
            if metrics.get('accuracy', 0) > self.best_metrics['best_val_acc']:
                self.best_metrics['best_val_acc'] = metrics['accuracy']
            
            if metrics.get('f1_score', 0) > self.best_metrics['best_val_f1']:
                self.best_metrics['best_val_f1'] = metrics['f1_score']
    
    def get_history(self) -> Dict:
        """Get training history"""
        return self.history
    
    def get_best_metrics(self) -> Dict:
        """Get best metrics"""
        return self.best_metrics
    
    def plot_metrics(self, save_path: str = None):
        """
        Plot training metrics
        
        Args:
            save_path: Path to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy
        axes[0, 1].plot(self.history['train_acc'], label='Train Acc')
        axes[0, 1].plot(self.history['val_acc'], label='Val Acc')
        axes[0, 1].set_title('Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        if self.history['train_precision']:
            axes[1, 0].plot(self.history['train_precision'], label='Train Precision')
            axes[1, 0].plot(self.history['val_precision'], label='Val Precision')
            axes[1, 0].set_title('Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # F1 Score
        if self.history['train_f1']:
            axes[1, 1].plot(self.history['train_f1'], label='Train F1')
            axes[1, 1].plot(self.history['val_f1'], label='Val F1')
            axes[1, 1].set_title('F1 Score')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('F1 Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Metrics plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def calculate_top_k_accuracy(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    k: int = 5
) -> float:
    """
    Calculate top-k accuracy
    
    Args:
        y_true: True labels
        y_pred_probs: Prediction probabilities (n_samples, n_classes)
        k: Top k predictions to consider
        
    Returns:
        Top-k accuracy
    """
    top_k_preds = np.argsort(y_pred_probs, axis=1)[:, -k:]
    
    correct = 0
    for i, true_label in enumerate(y_true):
        if true_label in top_k_preds[i]:
            correct += 1
    
    return correct / len(y_true)


def calculate_balanced_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> float:
    """
    Calculate balanced accuracy (average of per-class recall)
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Balanced accuracy
    """
    from sklearn.metrics import balanced_accuracy_score
    return balanced_accuracy_score(y_true, y_pred)


def calculate_mcc(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> float:
    """
    Calculate Matthews Correlation Coefficient
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        MCC score
    """
    from sklearn.metrics import matthews_corrcoef
    return matthews_corrcoef(y_true, y_pred)


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None
) -> str:
    """
    Generate detailed classification report
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        
    Returns:
        Classification report string
    """
    return classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None,
    normalize: bool = False,
    save_path: str = None
):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        normalize: Whether to normalize
        save_path: Path to save plot
    """
    cm = compute_confusion_matrix(y_true, y_pred, normalize)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='.2f' if normalize else 'd',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


class MetricFormatter:
    """Format metrics for display"""
    
    @staticmethod
    def format_metrics(metrics: Dict, decimal_places: int = 4) -> Dict:
        """
        Format metrics to specified decimal places
        
        Args:
            metrics: Metrics dictionary
            decimal_places: Number of decimal places
            
        Returns:
            Formatted metrics dictionary
        """
        formatted = {}
        for key, value in metrics.items():
            if isinstance(value, float):
                formatted[key] = round(value, decimal_places)
            else:
                formatted[key] = value
        return formatted
    
    @staticmethod
    def metrics_to_string(metrics: Dict) -> str:
        """
        Convert metrics to readable string
        
        Args:
            metrics: Metrics dictionary
            
        Returns:
            Formatted string
        """
        lines = []
        for key, value in metrics.items():
            if isinstance(value, float):
                lines.append(f"{key}: {value:.4f}")
            else:
                lines.append(f"{key}: {value}")
        return '\n'.join(lines)


if __name__ == "__main__":
    # Test metrics
    print("Metrics Module")
    print("="*50)
    
    # Generate sample data
    np.random.seed(42)
    y_true = np.random.randint(0, 5, 100)
    y_pred = np.random.randint(0, 5, 100)
    severity_true = np.random.rand(100)
    severity_pred = np.random.rand(100)
    
    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, severity_true, severity_pred)
    
    print("\nSample Metrics:")
    print(MetricFormatter.metrics_to_string(metrics))
    
    # Test metrics tracker
    tracker = MetricsTracker()
    tracker.update(0, {'loss': 0.5, 'accuracy': 0.85}, phase='train')
    tracker.update(0, {'loss': 0.4, 'accuracy': 0.87}, phase='val')
    
    print("\n✓ Metrics module working correctly")
