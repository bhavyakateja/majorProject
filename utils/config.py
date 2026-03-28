"""
Configuration Management
Centralized configuration for the project
"""

import os
import json
from dataclasses import dataclass, asdict
from typing import Optional, Dict
import yaml


@dataclass
class Config:
    """Configuration class for KrishiDrishti AI"""
    
    # Model Configuration
    model_name: str = "vit_base_patch16_224"
    num_classes: int = 15
    dropout_rate: float = 0.1
    
    # Training Configuration
    batch_size: int = 32
    epochs_stage1: int = 10  # Linear probing
    epochs_stage2: int = 20  # Fine-tuning
    lr_stage1: float = 3e-4  # Learning rate for stage 1
    lr_stage2_head: float = 1e-4  # Learning rate for head in stage 2
    lr_stage2_backbone: float = 1e-5  # Learning rate for backbone in stage 2
    weight_decay: float = 0.01
    label_smoothing: float = 0.1
    severity_loss_weight: float = 0.3
    
    # Scheduler Configuration
    scheduler_type: str = "cosine"
    warmup_epochs: int = 3
    min_lr: float = 1e-6
    
    # Data Configuration
    image_size: int = 224
    num_workers: int = 4
    pin_memory: bool = True
    
    # Augmentation Configuration
    use_augmentation: bool = True
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 0.2
    color_jitter: bool = True
    random_erasing: float = 0.25
    
    # Paths
    data_dir: str = "data"
    train_dir: str = "data/train"
    val_dir: str = "data/val"
    test_dir: str = "data/test"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    model_save_path: str = "models/weights"
    
    # Early Stopping
    early_stopping_patience: int = 7
    early_stopping_min_delta: float = 0.0001
    
    # Inference Configuration
    confidence_threshold: float = 0.5
    device: str = "auto"
    tta_enabled: bool = False
    tta_num_augmentations: int = 5
    
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    cors_origins: list = None
    
    # Logging Configuration
    log_level: str = "INFO"
    log_to_file: bool = True
    tensorboard_enabled: bool = True
    
    # Miscellaneous
    seed: int = 42
    num_gpus: int = 1
    mixed_precision: bool = True
    gradient_clip_norm: float = 1.0
    
    def __post_init__(self):
        """Initialize default values"""
        if self.cors_origins is None:
            self.cors_origins = ["*"]
    
    def save(self, path: str, format: str = "json"):
        """
        Save configuration to file
        
        Args:
            path: Output file path
            format: File format ('json' or 'yaml')
        """
        config_dict = asdict(self)
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        if format == "json":
            with open(path, 'w') as f:
                json.dump(config_dict, f, indent=4)
        elif format == "yaml":
            with open(path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        print(f"Configuration saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'Config':
        """
        Load configuration from file
        
        Args:
            path: Configuration file path
            
        Returns:
            Config object
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Configuration file not found: {path}")
        
        with open(path, 'r') as f:
            if path.endswith('.json'):
                config_dict = json.load(f)
            elif path.endswith(('.yaml', '.yml')):
                config_dict = yaml.safe_load(f)
            else:
                raise ValueError(f"Unsupported file format: {path}")
        
        return cls(**config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'Config':
        """
        Create Config from dictionary
        
        Args:
            config_dict: Configuration dictionary
            
        Returns:
            Config object
        """
        return cls(**config_dict)
    
    def update(self, updates: Dict):
        """
        Update configuration with new values
        
        Args:
            updates: Dictionary of updates
        """
        for key, value in updates.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"Warning: Unknown configuration key: {key}")
    
    def create_directories(self):
        """Create all necessary directories"""
        directories = [
            self.data_dir,
            self.train_dir,
            self.val_dir,
            self.test_dir,
            self.checkpoint_dir,
            self.log_dir,
            self.model_save_path
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        
        print("All directories created successfully")
    
    def validate(self) -> bool:
        """
        Validate configuration values
        
        Returns:
            True if valid, raises ValueError otherwise
        """
        # Validate learning rates
        if self.lr_stage1 <= 0 or self.lr_stage2_head <= 0 or self.lr_stage2_backbone <= 0:
            raise ValueError("Learning rates must be positive")
        
        # Validate batch size
        if self.batch_size <= 0:
            raise ValueError("Batch size must be positive")
        
        # Validate epochs
        if self.epochs_stage1 <= 0 or self.epochs_stage2 <= 0:
            raise ValueError("Epochs must be positive")
        
        # Validate image size
        if self.image_size <= 0:
            raise ValueError("Image size must be positive")
        
        # Validate confidence threshold
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1")
        
        print("Configuration validation passed")
        return True
    
    def to_dict(self) -> Dict:
        """Convert configuration to dictionary"""
        return asdict(self)
    
    def __repr__(self) -> str:
        """String representation"""
        lines = ["Configuration:"]
        for key, value in asdict(self).items():
            lines.append(f"  {key}: {value}")
        return '\n'.join(lines)


def get_default_config() -> Config:
    """
    Get default configuration
    
    Returns:
        Default Config object
    """
    return Config()


def load_config_from_env() -> Config:
    """
    Load configuration from environment variables
    
    Returns:
        Config object with values from environment
    """
    config = Config()
    
    # Override with environment variables
    env_mappings = {
        'MODEL_NAME': 'model_name',
        'NUM_CLASSES': ('num_classes', int),
        'BATCH_SIZE': ('batch_size', int),
        'LEARNING_RATE': ('lr_stage1', float),
        'EPOCHS': ('epochs_stage2', int),
        'DEVICE': 'device',
        'API_HOST': 'api_host',
        'API_PORT': ('api_port', int),
    }
    
    for env_var, config_attr in env_mappings.items():
        env_value = os.getenv(env_var)
        if env_value is not None:
            if isinstance(config_attr, tuple):
                attr_name, convert_type = config_attr
                setattr(config, attr_name, convert_type(env_value))
            else:
                setattr(config, config_attr, env_value)
    
    return config


# Global configuration instance
_config = None


def get_config() -> Config:
    """
    Get global configuration instance
    
    Returns:
        Config object
    """
    global _config
    if _config is None:
        _config = Config()
    return _config


def set_config(config: Config):
    """
    Set global configuration instance
    
    Args:
        config: Config object
    """
    global _config
    _config = config


if __name__ == "__main__":
    # Test configuration
    print("Configuration Management Module")
    print("="*50)
    
    # Create default config
    config = get_default_config()
    print("\nDefault Configuration:")
    print(config)
    
    # Validate
    config.validate()
    
    # Save to file
    config.save("config.json", format="json")
    print("\n✓ Configuration saved to config.json")
    
    # Load from file
    loaded_config = Config.load("config.json")
    print("\n✓ Configuration loaded from file")
    
    # Update configuration
    config.update({'batch_size': 64, 'epochs_stage2': 30})
    print(f"\n✓ Updated batch_size to {config.batch_size}")
    print(f"✓ Updated epochs_stage2 to {config.epochs_stage2}")
