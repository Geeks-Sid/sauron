from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nystrom_attention import NystromAttention

from aegis.utils.generic_utils import initialize_weights  # Keep if used elsewhere

from .activations import get_activation_fn
from .base_mil import BaseMILModel


class TransformerLayer(nn.Module):
    def __init__(self, dim=512, num_heads=8):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(
            dim=dim,
            dim_head=dim // num_heads,
            heads=num_heads,
            num_landmarks=dim // 2,
            pinv_iterations=6,  # as recommended by the Nystromformer paper
            residual=True,  # adds a depth-wise convolution of the values
            dropout=0.1,
        )

    def forward(self, x):
        return x + self.attn(self.norm(x))


class PPEG(nn.Module):  # Positional Pixel Embedding Generator
    def __init__(
        self, dim=512, kernel_size=7, groups_factor=1
    ):  # groups_factor to control groups=dim or groups=1
        super().__init__()
        # Using groups=dim makes them depthwise convolutions
        # Using groups=1 makes them standard convolutions mixing channels
        # Original TransMIL paper implies depthwise-like structure for PPEG
        groups = dim // groups_factor if groups_factor > 0 else 1

        self.proj = nn.Conv2d(dim, dim, kernel_size, 1, kernel_size // 2, groups=groups)
        self.proj1 = nn.Conv2d(
            dim, dim, kernel_size - 2, 1, (kernel_size - 2) // 2, groups=groups
        )
        self.proj2 = nn.Conv2d(
            dim, dim, kernel_size - 4, 1, (kernel_size - 4) // 2, groups=groups
        )

    def forward(self, x: torch.Tensor, H: int, W: int):
        # x: (batch_size, num_tokens, dim) where num_tokens = 1 (cls) + H*W (patches)
        batch_size, _, C = x.shape
        cls_token, feat_tokens = (
            x[:, :1],
            x[:, 1:],
        )  # Split CLS token and feature tokens

        # Reshape feature tokens to 2D grid: (B, H*W, C) -> (B, C, H, W)
        cnn_feat = feat_tokens.transpose(1, 2).view(batch_size, C, H, W)

        # Apply convolutions
        x_conv = (
            self.proj(cnn_feat) + self.proj1(cnn_feat) + self.proj2(cnn_feat) + cnn_feat
        )

        # Flatten back: (B, C, H, W) -> (B, H*W, C)
        x_processed_feats = x_conv.flatten(2).transpose(1, 2)

        # Concatenate CLS token back
        x_out = torch.cat((cls_token, x_processed_feats), dim=1)
        return x_out


class TransMIL(BaseMILModel):
    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        embed_dim: int = 512,
        num_transformer_layers: int = 2,
        num_attn_heads: int = 8,  # num_landmarks usually embed_dim // 2
        dropout_rate: float = 0.1,  # After the FC layer; attention uses 0.1 as published
        activation: str = "relu",
        is_survival: bool = False,
        metadata_dim: int = 0,
        metadata_fusion_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(
            in_dim=in_dim,
            n_classes=n_classes,
            is_survival=is_survival,
            metadata_dim=metadata_dim,
            metadata_fusion_dim=metadata_fusion_dim or embed_dim,
            bag_dim=embed_dim,
            **kwargs,
        )

        fc1_layers = [nn.Linear(in_dim, embed_dim)]
        fc1_layers.append(get_activation_fn(activation))
        if dropout_rate > 0:
            fc1_layers.append(nn.Dropout(dropout_rate))
        self.feature_extractor_fc = nn.Sequential(*fc1_layers)

        self.pos_layer_generator = PPEG(dim=embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        nn.init.normal_(self.cls_token, std=1e-6)  # Initialize CLS token

        # Transformer layers
        self.transformer_layers = nn.ModuleList([])
        for _ in range(num_transformer_layers):
            self.transformer_layers.append(
                TransformerLayer(dim=embed_dim, num_heads=num_attn_heads)
            )

        self.final_norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, n_classes)
        self.apply(initialize_weights)  # Assuming custom weight init

    def _forward_impl(self, x: torch.Tensor, metadata: Optional[torch.Tensor] = None):
        # x: (batch_size, num_instances, in_dim) - already normalized by base class
        batch_size = x.shape[0]

        instance_features = self.feature_extractor_fc(x.float())  # (B, N, embed_dim)

        # Prepare for PPEG: pad to make it squarish for H, W calculation
        num_instances = instance_features.shape[1]
        H_approx = W_approx = int(np.ceil(np.sqrt(num_instances)))
        padded_num_features = H_approx * W_approx

        if num_instances < padded_num_features:
            padding_size = padded_num_features - num_instances
            # Pad by repeating last few elements or zero padding
            # Using repeat of initial elements for padding (as in some implementations)
            padding_tensor = instance_features[:, :padding_size, :]
            # Or zero padding: torch.zeros(batch_size, padding_size, instance_features.shape[2], device=x.device)
            h_padded = torch.cat([instance_features, padding_tensor], dim=1)
        else:
            h_padded = instance_features[
                :, :padded_num_features, :
            ]  # Truncate if too many, or ensure N <= H_approx*W_approx

        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (B, 1, embed_dim)
        h_with_cls = torch.cat(
            (cls_tokens, h_padded), dim=1
        )  # (B, 1+padded_N, embed_dim)

        # First Transformer Layer (without PPEG)
        if len(self.transformer_layers) > 0:
            h_transformed = self.transformer_layers[0](h_with_cls)
        else:  # Should have at least one layer
            h_transformed = h_with_cls

        # PPEG positional encoding
        h_pos_encoded = self.pos_layer_generator(h_transformed, H_approx, W_approx)

        # Remaining Transformer Layers (if any, after PPEG)
        h_final_transformed = h_pos_encoded
        if len(self.transformer_layers) > 1:
            for i in range(1, len(self.transformer_layers)):
                h_final_transformed = self.transformer_layers[i](h_final_transformed)

        # Get CLS token representation
        cls_representation = self.final_norm(
            h_final_transformed[:, 0]
        )  # (B, embed_dim)
        cls_representation = self._fuse_metadata(cls_representation, metadata)

        logits = self.classifier(cls_representation)  # (B, n_classes)

        # Predictions
        predictions = torch.topk(logits, 1, dim=1)[1]

        if self.is_survival:
            hazards = torch.sigmoid(logits)
            survival_curves = torch.cumprod(1 - hazards, dim=1)
            return hazards, survival_curves, predictions, None, {}
        else:
            probabilities = F.softmax(logits, dim=1)
            return logits, probabilities, predictions, None, {}
