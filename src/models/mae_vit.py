import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer, Block
from functools import partial

IMG_SIZE = 64
PATCH_SIZE = 8
EMBED_DIM = 384


class MAE_ViT(nn.Module):
    """Masked Autoencoder with ViT-Small encoder for 12-channel Sentinel-2 imagery."""

    def __init__(self, mask_ratio=0.75):
        super().__init__()
        self.mask_ratio = mask_ratio

        # Encoder (ViT-Small: 384-dim, 12 layers, 6 heads)
        self.encoder = VisionTransformer(
            img_size=IMG_SIZE, patch_size=PATCH_SIZE, in_chans=12,
            embed_dim=EMBED_DIM, depth=12, num_heads=6, mlp_ratio=4,
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )

        # Lightweight decoder (192-dim, 4 layers, 3 heads)
        self.decoder_embed_dim = 192
        self.enc_to_dec = nn.Linear(EMBED_DIM, self.decoder_embed_dim)
        # Learnable mask token — replaces masked patches in the decoder input
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.decoder_embed_dim))

        num_patches = self.encoder.patch_embed.num_patches
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, self.decoder_embed_dim), requires_grad=False
        )
        self.decoder_blocks = nn.ModuleList([
            Block(self.decoder_embed_dim, 3, mlp_ratio=4, qkv_bias=True,
                  norm_layer=partial(nn.LayerNorm, eps=1e-6))
            for _ in range(4)
        ])
        self.decoder_norm = nn.LayerNorm(self.decoder_embed_dim)
        # Decoder predicts raw pixel values for each patch
        self.decoder_pred = nn.Linear(self.decoder_embed_dim, PATCH_SIZE ** 2 * 12)

        self._init_weights()

    def _init_weights(self):
        pos_embed = _get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1], IMG_SIZE // PATCH_SIZE, cls_token=True
        )
        self.decoder_pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        nn.init.normal_(self.mask_token, std=0.02)

    def _random_masking(self, x):
        """Randomly mask patches by shuffling indices; keep (1-mask_ratio) fraction."""
        N, L, D = x.shape
        keep = int(L * (1 - self.mask_ratio))
        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.ones(N, L, device=x.device)
        mask[:, :keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore

    def _forward_encoder(self, x):
        """Patch embed → add position embed → mask → transformer blocks."""
        x = self.encoder.patch_embed(x)
        x = x + self.encoder.pos_embed[:, 1:, :]
        x, mask, ids_restore = self._random_masking(x)
        cls_token = self.encoder.cls_token + self.encoder.pos_embed[:, :1, :]
        x = torch.cat((cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.encoder.blocks(x)
        x = self.encoder.norm(x)
        return x, mask, ids_restore

    def _forward_decoder(self, x, ids_restore):
        """Project to decoder dim → insert mask tokens → restore order → decode."""
        x = self.enc_to_dec(x)
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1)
        x = x + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        return x[:, 1:, :]

    def _patchify(self, imgs):
        """Rearrange image pixels into patch sequences for loss computation."""
        p = PATCH_SIZE
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 12, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(imgs.shape[0], h * w, p ** 2 * 12)

    def forward(self, imgs):
        """Full MAE forward pass. Returns MSE loss on masked patches only."""
        latent, mask, ids_restore = self._forward_encoder(imgs)
        pred = self._forward_decoder(latent, ids_restore)
        target = self._patchify(imgs)
        loss = ((pred - target) ** 2).mean(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        return loss


class ViTClassifier(nn.Module):
    """ViT-Small classifier initialized from MAE encoder weights."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.encoder = VisionTransformer(
            img_size=IMG_SIZE, patch_size=PATCH_SIZE, in_chans=12,
            embed_dim=EMBED_DIM, depth=12, num_heads=6, mlp_ratio=4,
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(EMBED_DIM, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # Use CLS token as the global image representation
        x = self.encoder.forward_features(x)
        return self.head(x[:, 0])

    def load_mae_weights(self, checkpoint_path):
        """Load encoder weights from a MAE pretraining checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = {k.replace("encoder.", ""): v for k, v in checkpoint.items() if k.startswith("encoder.")}
        msg = self.encoder.load_state_dict(state_dict, strict=False)
        print(f"MAE weights loaded: {msg}")


# --- Sinusoidal position embedding utilities ---

def _get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_size, grid_size)
    emb_h = _get_1d_sincos(embed_dim // 2, grid[0].reshape(-1))
    emb_w = _get_1d_sincos(embed_dim // 2, grid[1].reshape(-1))
    pos_embed = np.concatenate([emb_h, emb_w], axis=1)
    if cls_token:
        pos_embed = np.concatenate([np.zeros((1, embed_dim)), pos_embed], axis=0)
    return pos_embed


def _get_1d_sincos(embed_dim, pos):
    omega = np.arange(embed_dim // 2, dtype=np.float32) / (embed_dim / 2.0)
    omega = 1.0 / 10000 ** omega
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)
