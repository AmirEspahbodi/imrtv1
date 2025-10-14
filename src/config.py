# image_retrieval/config.py

from dataclasses import dataclass, field
from typing import Tuple

@dataclass
class ModelConfig:
    """Configuration for the model architecture."""
    # Uses a ResNet-50 stem and a Vision Transformer body
    backbone_name: str = "vit_base_patch16_224.augreg_in21k_ft_in1k" 
    embedding_dim: int = 768  # ViT-Base embedding dimension
    fusion_num_heads: int = 8
    fusion_num_layers: int = 2
    pretrained: bool = True

@dataclass
class DataConfig:
    """Configuration for data loading and processing."""
    data_path: str = "E:\\imrtv2\\augmented_car_accessories_dataset"
    image_size: Tuple[int, int] = (224, 224)
    num_views: int = 1 # We have 3 distinct angles per product [cite: 182]
    batch_size: int = 32
    num_workers: int = 8

@dataclass
class LossConfig:
    """Configuration for the loss function."""
    num_classes: int = 118 # Example: total number of unique products
    embedding_dim: int = ModelConfig.embedding_dim
    margin: float = 0.5
    alpha: float = 32.0 # Scaling factor for the loss

@dataclass
class TrainingConfig:
    """Configuration for the training process."""
    epochs: int = 100
    learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    device: str = "cuda"
    accelerator: str = "auto" # For PyTorch Lightning or Accelerate
    fast_dev_run: bool = False # For debugging: run one batch of train/val

@dataclass
class ProjectConfig:
    """Main configuration container."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

# Instantiate the main config
cfg = ProjectConfig()