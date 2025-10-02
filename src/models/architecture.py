# image_retrieval/models/architecture.py

import torch
import torch.nn as nn
import timm
from typing import List

from image_retrieval.config import cfg

class HybridFeatureExtractor(nn.Module):
    """
    A Hybrid ViT-CNN feature extractor.
    This implementation uses a pre-trained Vision Transformer from the `timm` library,
    which internally often uses a CNN-based patch embedding layer,
    embodying the hybrid principle[cite: 133, 134, 137].
    """
    def __init__(self, model_name: str, pretrained: bool, embedding_dim: int):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=pretrained)
        
        # The standard ViT uses the [CLS] token for classification. We will use it
        # as the image-level feature representation.
        # The number of features is the model's embedding dimension.
        num_features = self.model.head.in_features
        
        # We remove the final classification head to get the embedding vector
        self.model.head = nn.Identity()

        # Optional: Add a projection head if you want a different embedding dim
        self.projection = nn.Linear(num_features, embedding_dim) if num_features != embedding_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, H, W)
        embedding = self.model(x) # Shape: (B, num_features)
        projected_embedding = self.projection(embedding) # Shape: (B, embedding_dim)
        return projected_embedding

class AttentionFusionModule(nn.Module):
    """
    Fuses multi-view features using a Transformer Encoder.
    This allows the model to learn the cross-view relationships and produce
    a single, robust descriptor[cite: 196, 198, 199].
    """
    def __init__(self, embedding_dim: int, num_heads: int, num_layers: int):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, num_views, embedding_dim)
        B = x.shape[0]
        
        # Prepend a learnable [CLS] token to the sequence of view embeddings
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # Pass through the transformer encoder
        fused_features = self.transformer_encoder(x)
        
        # The output corresponding to the [CLS] token is the final fused descriptor
        fused_embedding = fused_features[:, 0, :] # Shape: (B, embedding_dim)
        return fused_embedding

class MultiViewModel(nn.Module):
    """
    The complete end-to-end multi-view model.
    """
    def __init__(self, model_cfg: cfg.model):
        super().__init__()
        self.feature_extractor = HybridFeatureExtractor(
            model_name=model_cfg.backbone_name,
            pretrained=model_cfg.pretrained,
            embedding_dim=model_cfg.embedding_dim
        )
        self.fusion_module = AttentionFusionModule(
            embedding_dim=model_cfg.embedding_dim,
            num_heads=model_cfg.fusion_num_heads,
            num_layers=model_cfg.fusion_num_layers
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, num_views, C, H, W)
        B, V, C, H, W = x.shape
        
        # Reshape to process all views in a single batch
        x = x.view(B * V, C, H, W)
        
        # Extract features for each view
        view_embeddings = self.feature_extractor(x) # Shape: (B*V, embedding_dim)
        
        # Reshape back to (B, num_views, embedding_dim)
        view_embeddings = view_embeddings.view(B, V, -1)
        
        # Fuse the view embeddings
        fused_embedding = self.fusion_module(view_embeddings)
        
        # Normalize the final embedding (common practice in DML)
        fused_embedding = nn.functional.normalize(fused_embedding, p=2, dim=1)
        
        return fused_embedding