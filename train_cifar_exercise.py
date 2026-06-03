"""
MAE ViT Training Script Exercise
=================================
Implement a training loop for the Masked Autoencoder on CIFAR-10.

Overview:
---------
  1. Load CIFAR-10 with appropriate transforms.
  2. Instantiate a small MAEViT model suitable for 32x32 images.
  3. Set up an AdamW optimizer.
  4. Run a training loop for several epochs, printing loss at each step.

Suggested config:
  - img_size=32, patch_size=4  → 8x8 = 64 patches
  - encoder_embed_dim=256, encoder_depth=4, encoder_num_heads=4
  - decoder_embed_dim=128, decoder_depth=2, decoder_num_heads=4
  - batch_size=64, lr=1e-3, epochs=5, mask_ratio=0.75
"""

import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from mae_vit import MAEViT


def get_dataloader(batch_size: int) -> DataLoader:
    """
    Build and return a DataLoader for the CIFAR-10 training set.

    Steps:
      1. Define a transform that converts images to tensors and normalizes
         each channel to mean=0.5, std=0.5.
      2. Download and load the CIFAR-10 training set using torchvision.
      3. Wrap it in a DataLoader with the given batch_size.
         Note: use num_workers=0 on Windows to avoid multiprocessing issues.

    Args:
        batch_size (int): Number of images per batch.

    Returns:
        DataLoader: Iterable over (imgs, labels) batches.
    """
    raise NotImplementedError


def build_model(device: str) -> MAEViT:
    """
    Instantiate and return a small MAEViT model moved to `device`.

    Use the suggested config from the module docstring above.
    The model should work on 32x32 CIFAR-10 images with patch_size=4.

    Args:
        device (str): "cuda" or "cpu".

    Returns:
        MAEViT: Model on the target device.
    """
    raise NotImplementedError


def train_one_epoch(
    model: MAEViT,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int,
) -> float:
    """
    Run one full epoch of MAE training.

    Steps:
      1. Set model to training mode.
      2. Iterate over batches from loader.
      3. Move images to device.
      4. Forward pass through model to get (loss, pred, mask).
      5. Zero gradients, backpropagate, step optimizer.
      6. Print loss every 100 steps.
      7. Return average loss over the epoch.

    Args:
        model     (MAEViT): The model to train.
        loader    (DataLoader): Training data loader.
        optimizer (Optimizer): AdamW optimizer.
        device    (str): "cuda" or "cpu".
        epoch     (int): Current epoch number (for logging).

    Returns:
        float: Average loss over all batches in the epoch.
    """
    raise NotImplementedError


def main():
    """
    Entry point. Wire together dataloader, model, optimizer, and training loop.

    Steps:
      1. Detect device (cuda if available, else cpu).
      2. Build dataloader and model.
      3. Create an AdamW optimizer with lr=1e-3.
      4. Loop for 5 epochs, calling train_one_epoch each time.
      5. Print average loss after each epoch.
      6. Print a final message when done.
    """
    raise NotImplementedError


if __name__ == "__main__":
    main()
