import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import DataLoader, TensorDataset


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


def _standardize(train_tab, val_tab, test_tab):
    mean = train_tab.mean(axis=0, keepdims=True)
    std = train_tab.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (train_tab - mean) / std, (val_tab - mean) / std, (test_tab - mean) / std, mean, std


def _predict(model, text_emb, image_emb, tabular, batch_size=256, device="cpu"):
    model.eval()
    preds = []
    dataset = TensorDataset(
        torch.tensor(text_emb, dtype=torch.float32),
        torch.tensor(image_emb, dtype=torch.float32),
        torch.tensor(tabular, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for text_batch, image_batch, tab_batch in loader:
            pred = model(
                text_batch.to(device),
                image_batch.to(device),
                tab_batch.to(device),
            )
            preds.append(pred.cpu().numpy())
    return np.expm1(np.concatenate(preds))


def train_cross_modal_with_cv(
    text_train,
    image_train,
    tab_train,
    y,
    text_test,
    image_test,
    tab_test,
    n_folds=5,
    epochs=5,
    batch_size=128,
    lr=1e-3,
    hidden=128,
    n_heads=4,
    dropout=0.1,
    device="cpu",
    groups=None,
):
    """
    Train the cross-modal network with K-fold validation.

    The network predicts log1p(price), then predictions are transformed back to
    price space for RMSE/MAE/R2 and ensembling.
    """
    device = torch.device(device)
    y_log = np.log1p(y).astype("float32")
    if groups is None:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        splits = splitter.split(text_train)
    else:
        splitter = GroupKFold(n_splits=n_folds)
        splits = splitter.split(text_train, y, groups)

    packages = []
    oof_preds = np.zeros(len(y))
    test_preds_by_fold = []
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        tab_tr, tab_val, tab_test_scaled, tab_mean, tab_std = _standardize(
            tab_train[train_idx], tab_train[val_idx], tab_test
        )

        model = PricePredictor(
            text_dim=text_train.shape[1],
            img_dim=image_train.shape[1],
            n_tabular=tab_train.shape[1],
            hidden=hidden,
            n_heads=n_heads,
            dropout=dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        dataset = TensorDataset(
            torch.tensor(text_train[train_idx], dtype=torch.float32),
            torch.tensor(image_train[train_idx], dtype=torch.float32),
            torch.tensor(tab_tr, dtype=torch.float32),
            torch.tensor(y_log[train_idx], dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model.train()
        for _ in range(epochs):
            for text_batch, image_batch, tab_batch, y_batch in loader:
                optimizer.zero_grad()
                pred = model(
                    text_batch.to(device),
                    image_batch.to(device),
                    tab_batch.to(device),
                )
                loss = loss_fn(pred, y_batch.to(device))
                loss.backward()
                optimizer.step()

        val_preds = np.clip(
            _predict(
                model,
                text_train[val_idx],
                image_train[val_idx],
                tab_val,
                batch_size=batch_size,
                device=device,
            ),
            0,
            None,
        )
        test_preds = np.clip(
            _predict(
                model,
                text_test,
                image_test,
                tab_test_scaled,
                batch_size=batch_size,
                device=device,
            ),
            0,
            None,
        )

        oof_preds[val_idx] = val_preds
        test_preds_by_fold.append(test_preds)

        rmse = np.sqrt(mean_squared_error(y[val_idx], val_preds))
        mae = mean_absolute_error(y[val_idx], val_preds)
        r2 = r2_score(y[val_idx], val_preds)
        fold_scores.append({"rmse": rmse, "mae": mae, "r2": r2})
        print(f"  Cross-modal Fold {fold}: RMSE={rmse:.2f}  MAE={mae:.2f}  R²={r2:.4f}")

        packages.append({
            "model": model.cpu(),
            "tab_mean": tab_mean,
            "tab_std": tab_std,
            "batch_size": batch_size,
        })

    overall_rmse = np.sqrt(mean_squared_error(y, oof_preds))
    overall_mae = mean_absolute_error(y, oof_preds)
    overall_r2 = r2_score(y, oof_preds)
    print(
        f"\n  Cross-modal Overall CV: RMSE={overall_rmse:.2f}  "
        f"MAE={overall_mae:.2f}  R²={overall_r2:.4f}"
    )

    return packages, oof_preds, np.mean(test_preds_by_fold, axis=0), fold_scores


def predict_cross_modal_packages(packages, text_emb, image_emb, tabular, device="cpu"):
    preds = []
    for package in packages:
        tab = (tabular - package["tab_mean"]) / package["tab_std"]
        preds.append(
            _predict(
                package["model"].to(device),
                text_emb,
                image_emb,
                tab,
                batch_size=package.get("batch_size", 256),
                device=device,
            )
        )
    return np.mean(preds, axis=0)
