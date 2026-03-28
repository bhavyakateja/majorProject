"""
Training script for Plant Disease ViT model
Implements two-stage training: linear probing then fine-tuning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import numpy as np
import os
import json
from tqdm import tqdm
from typing import Dict, Tuple
import time
from datetime import datetime

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.vit_model import create_model
from utils.metrics import compute_metrics, MetricsTracker
from utils.config import Config


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label smoothing cross entropy loss
    """
    
    def __init__(self, smoothing: float = 0.1):
        """
        Initialize label smoothing loss
        
        Args:
            smoothing: Smoothing factor
        """
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            pred: Predictions (batch_size, num_classes)
            target: Targets (batch_size,)
            
        Returns:
            Loss value
        """
        pred = pred.log_softmax(dim=-1)
        
        with torch.no_grad():
            # Create smoothed labels
            num_classes = pred.size(-1)
            smooth_label = torch.zeros_like(pred)
            smooth_label.fill_(self.smoothing / (num_classes - 1))
            smooth_label.scatter_(1, target.unsqueeze(1), self.confidence)
        
        loss = -torch.sum(smooth_label * pred, dim=-1)
        return loss.mean()


class EarlyStopping:
    """
    Early stopping to stop training when validation loss stops improving
    """
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0001):
        """
        Initialize early stopping
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop
        
        Args:
            val_loss: Current validation loss
            
        Returns:
            Whether to stop training
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop


class Trainer:
    """
    Trainer class for plant disease model
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Config,
        device: str = 'cuda'
    ):
        """
        Initialize trainer
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Configuration object
            device: Device to train on
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Loss functions
        self.classification_criterion = LabelSmoothingCrossEntropy(
            smoothing=config.label_smoothing
        )
        self.severity_criterion = nn.MSELoss()
        
        # Metrics tracker
        self.metrics_tracker = MetricsTracker()
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience
        )
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rate': []
        }
    
    def _setup_optimizer_stage1(self):
        """Setup optimizer for stage 1 (linear probing)"""
        # Only head parameters
        params = self.model.get_trainable_params()['head']
        
        self.optimizer = optim.AdamW(
            params,
            lr=self.config.lr_stage1,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.999)
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.epochs_stage1,
            eta_min=self.config.lr_stage1 * 0.01
        )
    
    def _setup_optimizer_stage2(self):
        """Setup optimizer for stage 2 (fine-tuning)"""
        # Different learning rates for backbone and head
        params = self.model.get_trainable_params()
        
        param_groups = [
            {'params': params['backbone'], 'lr': self.config.lr_stage2_backbone},
            {'params': params['head'], 'lr': self.config.lr_stage2_head}
        ]
        
        self.optimizer = optim.AdamW(
            param_groups,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.999)
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.epochs_stage2,
            eta_min=self.config.lr_stage2_backbone * 0.01
        )
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of metrics
        """
        self.model.train()
        
        total_loss = 0.0
        total_cls_loss = 0.0
        total_sev_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} [Train]')
        
        for batch_idx, (images, labels, severities) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            severities = severities.to(self.device).unsqueeze(1).float()
            
            # Forward pass
            self.optimizer.zero_grad()
            disease_logits, severity_scores = self.model(images)
            
            # Calculate losses
            cls_loss = self.classification_criterion(disease_logits, labels)
            sev_loss = self.severity_criterion(severity_scores, severities)
            
            # Combined loss
            loss = cls_loss + self.config.severity_loss_weight * sev_loss
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            total_cls_loss += cls_loss.item()
            total_sev_loss += sev_loss.item()
            
            _, predicted = disease_logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })
        
        metrics = {
            'loss': total_loss / len(self.train_loader),
            'cls_loss': total_cls_loss / len(self.train_loader),
            'sev_loss': total_sev_loss / len(self.train_loader),
            'accuracy': 100. * correct / total
        }
        
        return metrics
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        Validate the model
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        total_cls_loss = 0.0
        total_sev_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        all_sev_preds = []
        all_sev_true = []
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch+1} [Val]')
        
        with torch.no_grad():
            for images, labels, severities in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                severities = severities.to(self.device).unsqueeze(1).float()
                
                # Forward pass
                disease_logits, severity_scores = self.model(images)
                
                # Calculate losses
                cls_loss = self.classification_criterion(disease_logits, labels)
                sev_loss = self.severity_criterion(severity_scores, severities)
                loss = cls_loss + self.config.severity_loss_weight * sev_loss
                
                # Track metrics
                total_loss += loss.item()
                total_cls_loss += cls_loss.item()
                total_sev_loss += sev_loss.item()
                
                _, predicted = disease_logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Store for detailed metrics
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_sev_preds.extend(severity_scores.cpu().numpy().flatten())
                all_sev_true.extend(severities.cpu().numpy().flatten())
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': total_loss / (len(all_preds) // images.size(0)),
                    'acc': 100. * correct / total
                })
        
        # Compute detailed metrics
        detailed_metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_sev_true),
            np.array(all_sev_preds)
        )
        
        metrics = {
            'loss': total_loss / len(self.val_loader),
            'cls_loss': total_cls_loss / len(self.val_loader),
            'sev_loss': total_sev_loss / len(self.val_loader),
            'accuracy': 100. * correct / total,
            **detailed_metrics
        }
        
        return metrics
    
    def train_stage1(self) -> None:
        """Stage 1: Linear probing (frozen backbone)"""
        print("\n" + "="*60)
        print("STAGE 1: Linear Probing")
        print("="*60)
        
        # Freeze backbone
        self.model.freeze_backbone()
        
        # Setup optimizer
        self._setup_optimizer_stage1()
        
        # Train
        for epoch in range(self.config.epochs_stage1):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate(epoch)
            
            # Update scheduler
            self.scheduler.step()
            
            # Log metrics
            self._log_metrics(epoch, train_metrics, val_metrics, stage=1)
            
            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self._save_checkpoint(epoch, 'best_stage1.pth')
            
            # Early stopping
            if self.early_stopping(val_metrics['loss']):
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    
    def train_stage2(self) -> None:
        """Stage 2: Fine-tuning (unfrozen backbone)"""
        print("\n" + "="*60)
        print("STAGE 2: Fine-tuning")
        print("="*60)
        
        # Unfreeze backbone
        self.model.unfreeze_backbone()
        
        # Setup optimizer
        self._setup_optimizer_stage2()
        
        # Reset early stopping
        self.early_stopping = EarlyStopping(
            patience=self.config.early_stopping_patience
        )
        
        # Train
        for epoch in range(self.config.epochs_stage2):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate(epoch)
            
            # Update scheduler
            self.scheduler.step()
            
            # Log metrics
            self._log_metrics(epoch, train_metrics, val_metrics, stage=2)
            
            # Save best model
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self._save_checkpoint(epoch, 'best_model.pth')
            
            # Early stopping
            if self.early_stopping(val_metrics['loss']):
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    
    def _log_metrics(
        self, 
        epoch: int, 
        train_metrics: Dict, 
        val_metrics: Dict,
        stage: int
    ):
        """Log training metrics"""
        print(f"\n[Stage {stage}] Epoch {epoch+1}")
        print(f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}%")
        print(f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.2f}%")
        
        if 'precision' in val_metrics:
            print(f"Precision: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f}")
            print(f"F1 Score: {val_metrics['f1_score']:.4f}")
        
        # Update history
        self.history['train_loss'].append(train_metrics['loss'])
        self.history['val_loss'].append(val_metrics['loss'])
        self.history['train_acc'].append(train_metrics['accuracy'])
        self.history['val_acc'].append(val_metrics['accuracy'])
        self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
    
    def _save_checkpoint(self, epoch: int, filename: str):
        """Save model checkpoint"""
        checkpoint_dir = self.config.checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'config': self.config.__dict__
        }
        
        torch.save(checkpoint, os.path.join(checkpoint_dir, filename))
        print(f"Checkpoint saved: {filename}")
    
    def train(self):
        """Complete training pipeline"""
        start_time = time.time()
        
        # Stage 1: Linear probing
        self.train_stage1()
        
        # Stage 2: Fine-tuning
        self.train_stage2()
        
        # Save final model
        self._save_checkpoint(-1, 'final_model.pth')
        
        # Save training history
        self._save_history()
        
        elapsed_time = time.time() - start_time
        print(f"\nTraining completed in {elapsed_time/3600:.2f} hours")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
    
    def _save_history(self):
        """Save training history to JSON"""
        history_path = os.path.join(self.config.checkpoint_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f"Training history saved to {history_path}")


if __name__ == "__main__":
    print("Training module loaded")
    print("Use Trainer class to train the model")
