# image_retrieval/models/architecture.py

# ... (HybridFeatureExtractor and AttentionFusionModule are unchanged) ...
import torch
import torch.nn as nn
import timm
from typing import List

from src.config import cfg # Assuming your config is accessible

class HybridFeatureExtractor(nn.Module):
    # ... (no changes needed here) ...
    def __init__(self, model_name: str, pretrained: bool, embedding_dim: int):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=pretrained)
        num_features = self.model.head.in_features
        self.model.head = nn.Identity()
        self.projection = nn.Linear(num_features, embedding_dim) if num_features != embedding_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding = self.model(x)
        projected_embedding = self.projection(embedding)
        return projected_embedding


class AttentionFusionModule(nn.Module):
    # ... (no changes needed here) ...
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
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        fused_features = self.transformer_encoder(x)
        fused_embedding = fused_features[:, 0, :]
        return fused_embedding


class MultiViewModel(nn.Module):
    """
    UPDATED end-to-end multi-view model.
    Can now handle both multi-view (training) and single-view (evaluation) inputs.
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
        view_embeddings = self.feature_extractor(x)
        
        # If we only have one view (evaluation), bypass the fusion module
        if V == 1:
            final_embedding = view_embeddings
        else:
            # Reshape back to (B, num_views, embedding_dim) for fusion
            view_embeddings = view_embeddings.view(B, V, -1)
            # Fuse the view embeddings
            final_embedding = self.fusion_module(view_embeddings)
        
        # Normalize the final embedding
        final_embedding = nn.functional.normalize(final_embedding, p=2, dim=1)
        
        return final_embedding