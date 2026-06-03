"""
Masked Autoencoder (MAE) with Vision Transformer (ViT) Backbone
================================================================
Assignment: Implement a Masked Autoencoder following the paper:
  "Masked Autoencoders Are Scalable Vision Learners" (He et al., 2021)
  https://arxiv.org/abs/2111.06377

Overview:
---------
MAE is a self-supervised pre-training method for vision models. During training:
  1. An image is split into non-overlapping patches.
  2. A large random subset of patches (e.g. 75%) is masked out.
  3. The ViT encoder processes only the VISIBLE patches.
  4. The decoder receives encoder outputs + learnable mask tokens for all positions,
     and reconstructs the pixel values of the MASKED patches.
  5. Loss is MSE on the masked patches only (optionally in pixel space or normalized).

Modules to implement:
  - PatchEmbed
  - MultiHeadSelfAttention
  - TransformerBlock
  - MAEEncoder
  - MAEDecoder
  - MAEViT  (top-level model)
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# 1. Patch Embedding
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """
    Splits an image into non-overlapping patches and linearly projects each patch
    to an embedding vector of dimension `embed_dim`.

    Concretely, given an image of shape (B, C, H, W):
      - Divide it into a grid of (H // patch_size) x (W // patch_size) patches.
      - Each patch has shape (patch_size, patch_size, C) and is flattened to a
        vector of length patch_size^2 * C.
      - Apply a learned linear projection to produce an embedding of size embed_dim.

    This can be implemented efficiently with a single Conv2d whose kernel size
    and stride both equal `patch_size`.

    Args:
        img_size   (int): Side length of the input image (assumed square). Default: 224.
        patch_size (int): Side length of each square patch. Default: 16.
        in_chans   (int): Number of input image channels. Default: 3.
        embed_dim  (int): Dimensionality of the patch embedding. Default: 768.

    Attributes:
        num_patches (int): Total number of patches = (img_size // patch_size) ** 2.
        proj (nn.Conv2d): Convolutional projection layer.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input image of shape (B, C, H, W).

        Returns:
            torch.Tensor: Patch embeddings of shape (B, num_patches, embed_dim).
        """
        # (B, C, H, W) -> (B, embed_dim, H/P, W/P) -> (B, embed_dim, N) -> (B, N, embed_dim)
        x = self.proj(x)          # (B, embed_dim, grid_h, grid_w)
        x = x.flatten(2)          # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)     # (B, num_patches, embed_dim)
        return x


# ---------------------------------------------------------------------------
# 2. Multi-Head Self-Attention
# ---------------------------------------------------------------------------

class MultiHeadSelfAttention(nn.Module):
    """
    Standard scaled dot-product multi-head self-attention.

    Given an input sequence of shape (B, N, D):
      1. Project to queries Q, keys K, values V each of shape (B, N, D).
      2. Split into `num_heads` heads, each of dimension head_dim = D // num_heads.
      3. Compute attention scores: softmax(Q K^T / sqrt(head_dim)).
      4. Weighted sum of values, concatenate heads, apply output projection.

    Args:
        embed_dim  (int): Total embedding dimension D. Default: 768.
        num_heads  (int): Number of attention heads. Default: 12.
        attn_drop  (float): Dropout probability on attention weights. Default: 0.0.
        proj_drop  (float): Dropout probability on the output projection. Default: 0.0.

    Note:
        embed_dim must be divisible by num_heads.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim                          # fix 1: save embed_dim
        assert embed_dim % num_heads == 0
        self.proj_q = nn.Linear(embed_dim, embed_dim)
        self.proj_k = nn.Linear(embed_dim, embed_dim)
        self.proj_v = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)    # fix 4: output projection
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        head_dim = self.embed_dim // self.num_heads
        q = self.proj_q(x).view(B, S, self.num_heads, head_dim).transpose(1, 2)  # (B, H, S, head_dim)
        k = self.proj_k(x).view(B, S, self.num_heads, head_dim).transpose(1, 2)
        v = self.proj_v(x).view(B, S, self.num_heads, head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / (head_dim ** 0.5)  # fix 2: transpose last 2 dims; fix 3: sqrt as float
        attn = self.attn_drop(attn.softmax(dim=-1))            # fix 4: softmax over key dim

        out = (attn @ v).transpose(1, 2).reshape(B, S, self.embed_dim)  # fix 4: correct reshape order
        return self.proj_drop(self.out_proj(out))
    


        


# ---------------------------------------------------------------------------
# 3. MLP Block
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """
    Two-layer feed-forward MLP used inside each Transformer block.

    Architecture:
        Linear(in_features, hidden_features) -> GELU -> Dropout
        -> Linear(hidden_features, out_features) -> Dropout

    Args:
        in_features  (int): Input feature dimension.
        hidden_features (int): Hidden layer dimension (typically 4x in_features).
        out_features (int): Output feature dimension. Defaults to in_features.
        drop (float): Dropout probability. Default: 0.0.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_features = hidden_features or in_features   # fix 1: resolve None default
        out_features = out_features or in_features
        self.w1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()                               # fix 2: activation
        self.w2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)                       # fix 3: dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input of shape (B, N, in_features).

        Returns:
            torch.Tensor: Output of shape (B, N, out_features).
        """
        return self.drop(self.w2(self.act(self.w1(x))))    # fix 4: return + GELU + dropout


# ---------------------------------------------------------------------------
# 4. Transformer Block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """
    A single ViT Transformer block consisting of:
      - LayerNorm -> MultiHeadSelfAttention  (with residual)
      - LayerNorm -> MLP                      (with residual)

    Pre-norm formulation (norm applied before each sub-layer):
        x = x + Attention(LayerNorm(x))
        x = x + MLP(LayerNorm(x))

    Args:
        embed_dim   (int): Embedding dimension. Default: 768.
        num_heads   (int): Number of attention heads. Default: 12.
        mlp_ratio   (float): Ratio of MLP hidden dim to embed_dim. Default: 4.0.
        attn_drop   (float): Attention dropout. Default: 0.0.
        proj_drop   (float): Projection / MLP dropout. Default: 0.0.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)                                        # fix 1: correct casing, fix 2: two norms
        self.norm2 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadSelfAttention(embed_dim, num_heads, attn_drop, proj_drop)
        self.mlp = MLP(embed_dim, hidden_features=int(embed_dim * mlp_ratio))      # fix 3: correct args

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input of shape (B, N, embed_dim).

        Returns:
            torch.Tensor: Output of shape (B, N, embed_dim).
        """
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))                                            # fix 4: norm before MLP
        return x


# ---------------------------------------------------------------------------
# 5. MAE Encoder
# ---------------------------------------------------------------------------

class MAEEncoder(nn.Module):
    """
    ViT encoder for MAE. Processes only the VISIBLE (unmasked) patches.

    Pipeline:
      1. Embed all patches with PatchEmbed.
      2. Add sinusoidal or learned positional embeddings to ALL patch tokens.
      3. Randomly mask out `mask_ratio` fraction of tokens by removing them
         from the sequence. Record the mask and the shuffled indices so that
         the decoder can restore the original spatial order.
      4. Prepend a learnable [CLS] token (with its own positional embedding).
      5. Pass the visible tokens through `depth` TransformerBlocks.
      6. Apply a final LayerNorm.

    Args:
        img_size    (int): Input image size. Default: 224.
        patch_size  (int): Patch size. Default: 16.
        in_chans    (int): Input channels. Default: 3.
        embed_dim   (int): Encoder embedding dimension. Default: 768.
        depth       (int): Number of Transformer blocks. Default: 12.
        num_heads   (int): Number of attention heads. Default: 12.
        mlp_ratio   (float): MLP expansion ratio. Default: 4.0.
        mask_ratio  (float): Fraction of patches to mask. Default: 0.75.
        drop_rate   (float): Dropout rate. Default: 0.0.
        attn_drop_rate (float): Attention dropout rate. Default: 0.0.

    Returns (from forward):
        latent      (torch.Tensor): Encoded visible tokens, shape (B, N_vis+1, embed_dim).
        mask        (torch.Tensor): Binary mask of shape (B, num_patches),
                                    1 = masked, 0 = visible.
        ids_restore (torch.Tensor): Indices to restore original patch order,
                                    shape (B, num_patches).
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        mask_ratio: float = 0.75,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.mask_ratio = mask_ratio
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, attn_drop_rate, drop_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.grid_size = img_size // patch_size


    def random_masking(
        self, x: torch.Tensor, mask_ratio: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Perform per-sample random masking by shuffling patch tokens.

        Strategy: generate a random noise vector per sample, argsort it to get
        a random permutation, keep the first (1 - mask_ratio) fraction as visible,
        and record the inverse permutation (`ids_restore`) for the decoder.

        Args:
            x          (torch.Tensor): Patch embeddings of shape (B, N, D).
            mask_ratio (float): Fraction of tokens to mask.

        Returns:
            x_masked    (torch.Tensor): Visible tokens, shape (B, N_vis, D).
            mask        (torch.Tensor): Binary mask, shape (B, N).
                                        1 indicates a masked (removed) token.
            ids_restore (torch.Tensor): Indices to unshuffle back to original order,
                                        shape (B, N).
        """
        B, N, D = x.shape
        noise = torch.rand(B, N, device=x.device)                              # fix 1: torch.rand not torch.random
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)                        # fix 6: consistent name
        N_vis = int(N * (1 - mask_ratio))                                      # fix 2: int()
        ids_keep = ids_shuffle[:, :N_vis]
        x_masked = torch.gather(x, dim=1,                                      # fix 3: dim=1 required
                       index=ids_keep.unsqueeze(-1).expand(-1, -1, D))         # fix 4: unsqueeze not unsequeeze
        mask = torch.ones(B, N, device=x.device)                               # fix 5: ones, scatter 0 for visible
        mask.scatter_(1, ids_keep, 0)

        return x_masked, mask, ids_restore

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        patched = self.patch_embed(x)
        B, N, D = patched.shape

        # i values for the sin/cos formula: 0, 1, ..., D/4-1
        i = torch.arange(D // 4, dtype=torch.float32, device=x.device)  # (D/4,)

        # actual 2D row and col for each patch index 0..N-1
        patch_idx = torch.arange(N, device=x.device)                    # (N,)
        row_idx = (patch_idx // self.grid_size).float()                  # (N,)
        col_idx = (patch_idx % self.grid_size).float()                   # (N,)

        # angles: (N, D/4)
        row_angles = row_idx.unsqueeze(1) / (10000 ** (2 * i / (D // 2)))
        col_angles = col_idx.unsqueeze(1) / (10000 ** (2 * i / (D // 2)))

        # build pos embed (N, D): [sin_row, cos_row, sin_col, cos_col]
        pos_embed = torch.zeros(N, D, device=x.device)
        pos_embed[:, 0:D//2:2] = row_angles.sin()
        pos_embed[:, 1:D//2:2] = row_angles.cos()
        pos_embed[:, D//2::2]  = col_angles.sin()
        pos_embed[:, D//2+1::2] = col_angles.cos()

        patched = patched + pos_embed.unsqueeze(0)                       # (B, N, D)

        patched, mask, ids_restore = self.random_masking(patched, self.mask_ratio)  # (B, N_vis, D)

        cls_token = self.cls_token.expand(B, -1, -1)                     # (B, 1, D)
        patched = torch.cat([cls_token, patched], dim=1)                 # fix: list, CLS first, assign result  (B, N_vis+1, D)

        for block in self.blocks:
            patched = block(patched)
        patched = self.norm(patched)

        return patched, mask, ids_restore

        




# ---------------------------------------------------------------------------
# 6. MAE Decoder
# ---------------------------------------------------------------------------

class MAEDecoder(nn.Module):
    """
    Lightweight Transformer decoder for MAE reconstruction.

    The decoder is intentionally narrow and shallow (e.g. embed_dim=512, depth=8)
    so that most of the representation capacity lives in the encoder.

    Pipeline:
      1. Project encoder output tokens to decoder embedding dim via a linear layer.
      2. Append learnable mask tokens for every masked position.
      3. Unshuffle all tokens (visible + mask) back to original spatial order
         using `ids_restore`.
      4. Add decoder positional embeddings (for all num_patches + 1 positions).
      5. Pass through `depth` TransformerBlocks.
      6. Apply LayerNorm and a final linear projection to predict pixel values
         for each patch: output shape (B, num_patches, patch_size^2 * in_chans).
      7. Remove the CLS token from the output before returning.

    Args:
        num_patches      (int): Total number of patches from the encoder.
        encoder_embed_dim (int): Encoder embedding dimension (for input projection).
        decoder_embed_dim (int): Decoder embedding dimension. Default: 512.
        depth            (int): Number of decoder Transformer blocks. Default: 8.
        num_heads        (int): Number of decoder attention heads. Default: 16.
        mlp_ratio        (float): MLP expansion ratio. Default: 4.0.
        patch_size       (int): Patch size (to compute reconstruction target dim).
        in_chans         (int): Number of image channels. Default: 3.
        drop_rate        (float): Dropout rate. Default: 0.0.
        attn_drop_rate   (float): Attention dropout rate. Default: 0.0.
    """

    def __init__(
        self,
        num_patches: int,
        encoder_embed_dim: int,
        decoder_embed_dim: int = 512,
        depth: int = 8,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        patch_size: int = 16,
        in_chans: int = 3,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.decoder_embed_dim = decoder_embed_dim
        self.proj = nn.Linear(encoder_embed_dim, decoder_embed_dim)
        self.masked_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(decoder_embed_dim, num_heads, mlp_ratio, attn_drop_rate, drop_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(decoder_embed_dim)
        self.head = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans)

    def forward(
        self,
        x: torch.Tensor,
        ids_restore: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x           (torch.Tensor): Encoded visible tokens + CLS token,
                                        shape (B, N_vis + 1, encoder_embed_dim).
            ids_restore (torch.Tensor): Indices to restore original patch order,
                                        shape (B, num_patches).

        Returns:
            torch.Tensor: Predicted pixel values for each patch,
                          shape (B, num_patches, patch_size^2 * in_chans).
        """
        B, _, _ = x.shape
        _, N = ids_restore.shape
        D = self.decoder_embed_dim
        x = self.proj(x)
        cls_token = x[:, :1, :]
        rest_of_x = x[:, 1:, :]
        N_vis = rest_of_x.shape[1]
        D = self.decoder_embed_dim
        patch_tokens = torch.cat([rest_of_x, self.masked_token.expand(B, N - N_vis, -1)], dim=1)  # (B, N, D)
        patch_tokens = torch.gather(patch_tokens, dim=1,
                           index=ids_restore.unsqueeze(-1).expand(-1, -1, D))  # unshuffle

        x = torch.cat([cls_token, patch_tokens], dim=1)                   # (B, N+1, D)
        x = x + self.decoder_pos_embed

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        return self.head(x[:, 1:, :])                                     # remove CLS, predict pixels (B, N, patch_dim)
        


# ---------------------------------------------------------------------------
# 7. MAE ViT (Top-Level Model)
# ---------------------------------------------------------------------------

class MAEViT(nn.Module):
    """
    Full Masked Autoencoder with Vision Transformer backbone.

    Combines MAEEncoder and MAEDecoder into a single model used for pre-training.
    At inference / fine-tuning, only the encoder is typically used.

    Training objective:
      - Reconstruct pixel values of masked patches from visible context.
      - Loss: mean squared error (MSE) between predicted and target patches,
        computed ONLY over masked positions.
      - Optional: normalize each patch's pixels to zero mean / unit variance
        before computing the target (set `norm_pix_loss=True`).

    Args:
        img_size         (int): Input image size. Default: 224.
        patch_size       (int): Patch size. Default: 16.
        in_chans         (int): Number of input channels. Default: 3.
        encoder_embed_dim (int): Encoder embedding dimension. Default: 768.
        encoder_depth    (int): Number of encoder Transformer blocks. Default: 12.
        encoder_num_heads (int): Encoder attention heads. Default: 12.
        decoder_embed_dim (int): Decoder embedding dimension. Default: 512.
        decoder_depth    (int): Number of decoder Transformer blocks. Default: 8.
        decoder_num_heads (int): Decoder attention heads. Default: 16.
        mlp_ratio        (float): MLP hidden dim ratio. Default: 4.0.
        mask_ratio       (float): Fraction of patches to mask. Default: 0.75.
        norm_pix_loss    (bool): If True, normalize patch pixels before computing
                                 loss target. Default: False.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        encoder_embed_dim: int = 768,
        encoder_depth: int = 12,
        encoder_num_heads: int = 12,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 8,
        decoder_num_heads: int = 16,
        mlp_ratio: float = 4.0,
        mask_ratio: float = 0.75,
        norm_pix_loss: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        self.norm_pix_loss = norm_pix_loss
        num_patches = (img_size // patch_size) ** 2
        self.encoder = MAEEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=encoder_embed_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=mlp_ratio,
            mask_ratio=mask_ratio,
        )
        self.decoder = MAEDecoder(
            num_patches=num_patches,
            encoder_embed_dim=encoder_embed_dim,
            decoder_embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            mlp_ratio=mlp_ratio,
            patch_size=patch_size,
            in_chans=in_chans,
        )

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Convert images into a sequence of flattened patch vectors.

        Args:
            imgs (torch.Tensor): Input images of shape (B, C, H, W).

        Returns:
            torch.Tensor: Patches of shape (B, num_patches, patch_size^2 * C).
        """
        B, C, H, W  = imgs.shape
        patch_size = self.patch_size
        imgs = imgs.reshape(B, C, H // patch_size, patch_size, W // patch_size, patch_size)
        return imgs.permute(0, 2, 4, 3, 5, 1).reshape(B, H//patch_size * W//patch_size, patch_size * patch_size * C)



        

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct images from a sequence of flattened patch vectors.
        Inverse of `patchify`.

        Args:
            x (torch.Tensor): Patches of shape (B, num_patches, patch_size^2 * C).

        Returns:
            torch.Tensor: Reconstructed images of shape (B, C, H, W).
        """
        B, num_patches, patch_size_square_c = x.shape
        patch_size = self.patch_size
        img_size = self.img_size
        x = x.reshape(B, img_size // patch_size, img_size//patch_size, patch_size, patch_size, int(patch_size_square_c // patch_size ** 2 ))
        return x.permute(0, 5, 1, 3, 2, 4).reshape(B, int(patch_size_square_c // patch_size ** 2), img_size, img_size)



    def compute_loss(
        self,
        imgs: torch.Tensor,
        pred: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute MSE loss over masked patches only.

        Steps:
          1. Patchify `imgs` to get the ground-truth patch targets.
          2. If `norm_pix_loss` is True, normalize each patch to zero mean
             and unit variance.
          3. Compute per-element MSE between `pred` and the target.
          4. Average over the masked positions (where mask == 1).

        Args:
            imgs (torch.Tensor): Original images, shape (B, C, H, W).
            pred (torch.Tensor): Decoder predictions, shape (B, num_patches, patch_dim).
            mask (torch.Tensor): Binary mask, shape (B, num_patches).
                                  1 = masked patch (should be reconstructed).

        Returns:
            torch.Tensor: Scalar loss value.
        """
        ground_truth_imgs = self.patchify(imgs) # B, num_patches, pixels
        if self.norm_pix_loss:
            mean = ground_truth_imgs.mean(dim = 2, keepdim = True)
            std = ground_truth_imgs.std(dim = 2, keepdim = True)
            ground_truth_imgs = (ground_truth_imgs - mean) / (std + 0.00000001)
        square = ((pred - ground_truth_imgs)**2)
        return (square.mean(dim = 2))[mask == 1].mean()


    def forward(
        self, imgs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full MAE forward pass: encode visible patches, decode all positions,
        compute reconstruction loss.

        Args:
            imgs (torch.Tensor): Input images of shape (B, C, H, W).

        Returns:
            loss (torch.Tensor): Scalar MAE reconstruction loss.
            pred (torch.Tensor): Decoder predictions, shape (B, num_patches, patch_dim).
            mask (torch.Tensor): Binary mask, shape (B, num_patches).
        """
        x_masked, mask, ids_restore = self.encoder(imgs)
        decoder_output = self.decoder(x_masked, ids_restore)
        loss = self.compute_loss(imgs, decoder_output, mask)
        return loss, decoder_output, mask



# ---------------------------------------------------------------------------
# 8. Model Factory Helpers
# ---------------------------------------------------------------------------

def mae_vit_base_patch16(**kwargs) -> MAEViT:
    """
    MAE-Base: ViT-Base encoder (embed_dim=768, depth=12, heads=12)
              with a standard decoder (embed_dim=512, depth=8, heads=16).
    Patch size 16x16, image size 224x224 -> 196 patches.
    """
    raise NotImplementedError


def mae_vit_large_patch16(**kwargs) -> MAEViT:
    """
    MAE-Large: ViT-Large encoder (embed_dim=1024, depth=24, heads=16)
               with a standard decoder (embed_dim=512, depth=8, heads=16).
    """
    raise NotImplementedError


def mae_vit_huge_patch14(**kwargs) -> MAEViT:
    """
    MAE-Huge: ViT-Huge encoder (embed_dim=1280, depth=32, heads=16)
              with a standard decoder (embed_dim=512, depth=8, heads=16).
    Patch size 14x14.
    """
    raise NotImplementedError
