"""
Quick sanity-check training run on CIFAR-10 with a tiny MAEViT.
Verifies shapes, forward pass, and that loss decreases.
"""

import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from mae_vit import MAEViT

# ── config ────────────────────────────────────────────────────────────────────
IMG_SIZE    = 32
PATCH_SIZE  = 4     # 32/4 = 8x8 = 64 patches
BATCH_SIZE  = 64
LR          = 1e-3
EPOCHS      = 5
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    # ── data ──────────────────────────────────────────────────────────────────
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # ── model ─────────────────────────────────────────────────────────────────
    model = MAEViT(
        img_size          = IMG_SIZE,
        patch_size        = PATCH_SIZE,
        in_chans          = 3,
        encoder_embed_dim = 256,
        encoder_depth     = 4,
        encoder_num_heads = 4,
        decoder_embed_dim = 128,
        decoder_depth     = 2,
        decoder_num_heads = 4,
        mlp_ratio         = 4.0,
        mask_ratio        = 0.75,
    ).to(DEVICE)

    print(f"Training on {DEVICE}")
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    # ── training loop ─────────────────────────────────────────────────────────
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for step, (imgs, _) in enumerate(train_loader):
            imgs = imgs.to(DEVICE)
            loss, pred, mask = model(imgs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if step % 100 == 0:
                print(f"epoch {epoch+1} step {step:4d} | loss {loss.item():.4f}")

        avg = total_loss / len(train_loader)
        print(f"-- epoch {epoch+1} avg loss: {avg:.4f}\n")

    print("Done. If loss decreased, the model is training correctly.")

if __name__ == "__main__":
    main()
