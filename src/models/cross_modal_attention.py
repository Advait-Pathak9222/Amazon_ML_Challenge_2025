import torch
import torch.nn as nn
import numpy as np


class CrossModalAttention(nn.Module):
    """
    Simple cross-attention between text and image features.

    The idea: let text features "attend" to image features so the model
    can learn which visual aspects matter for pricing. For example,
    a product description mentioning "leather" should attend to the
    texture visible in the image.

    Input:  text_emb (batch, text_dim), image_emb (batch, img_dim)
    Output: fused (batch, output_dim)
    """

    def __init__(self, text_dim=768, img_dim=512, hidden=256, n_heads=4, dropout=0.1):
        super().__init__()

        # project both modalities to same dimension
        self.text_proj = nn.Linear(text_dim, hidden)
        self.img_proj = nn.Linear(img_dim, hidden)

        # multi-head attention: text queries, image keys/values
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

        # feedforward after attention
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, text_emb, image_emb):
        # project to common space
        text_h = self.text_proj(text_emb).unsqueeze(1)   # (B, 1, H)
        img_h = self.img_proj(image_emb).unsqueeze(1)    # (B, 1, H)

        # cross attention: text attends to image
        attn_out, _ = self.attention(
            query=text_h,
            key=img_h,
            value=img_h,
        )

        # residual + norm
        h = self.norm1(text_h + self.dropout(attn_out))

        # feedforward
        ff_out = self.ffn(h)
        h = self.norm2(h + self.dropout(ff_out))

        return h.squeeze(1)  # (B, hidden)


class PricePredictor(nn.Module):
    """
    Full model that combines:
    - Cross-modal attention (text + image)
    - Tabular features (quantity, brand freq, etc.)
    - Final regression head
    """

    def __init__(self, text_dim=768, img_dim=512, n_tabular=10,
                 hidden=256, n_heads=4, dropout=0.1):
        super().__init__()

        self.cross_modal = CrossModalAttention(
            text_dim=text_dim,
            img_dim=img_dim,
            hidden=hidden,
            n_heads=n_heads,
            dropout=dropout,
        )

        # tabular features go through their own small network
        self.tab_net = nn.Sequential(
            nn.Linear(n_tabular, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
        )

        # combine everything for final prediction
        combined_dim = hidden + 64  # cross-modal + tabular
        self.head = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, text_emb, image_emb, tabular):
        # fuse text and image
        fused = self.cross_modal(text_emb, image_emb)

        # process tabular
        tab_h = self.tab_net(tabular)

        # combine and predict
        combined = torch.cat([fused, tab_h], dim=1)
        price = self.head(combined)

        return price.squeeze(1)
