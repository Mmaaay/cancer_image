import os
import sys
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

sys.path.append(os.path.join(os.path.abspath(os.path.dirname(__file__)), ".."))
from dataset import CancerDataset  # pylint: disable=wrong-import-position


# ============================================================================
# Model definition
# ============================================================================

class ConvBlock(nn.Module):
    """Two consecutive conv-batchnorm-relu layers."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        #a convolutional block with two conv layers, each followed by batch normalization and ReLU activation
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        #Forward method for ConvBlock
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SimpleSegNet(nn.Module):
    """Straightforward encoder-decoder CNN for multi-label masks."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        # downsampling path, each step consisting of a ConvBlock followed by max pooling
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)

        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4) 

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)

        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(x)
        x = self.pool1(enc1)

        enc2 = self.enc2(x)
        x = self.pool2(enc2)
        
        enc3 = self.enc3(x)
        x = self.pool3(enc3)

        x = self.bottleneck(x)

        x = self.up3(x)
        x = torch.cat([x, enc3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, enc2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, enc1], dim=1)
        x = self.dec1(x)

        return self.head(x)


# ============================================================================
# Training helpers
# ============================================================================

def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = (0, 2, 3)
    intersection = torch.sum(probs * targets, dims)
    union = torch.sum(probs, dims) + torch.sum(targets, dims)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


def create_dataloaders(
    batch_size: int,
    img_size: Tuple[int, int],
    val_split: float,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    base_dir = os.path.join(os.path.abspath(os.path.dirname(__file__)), "..")
    csv_file = os.path.join(base_dir, "dataset", "train.csv")
    root_dir = os.path.join(base_dir, "dataset", "train")

    dataset = CancerDataset(csv_file, root_dir, img_size=img_size)
    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def _log_progress(stage: str, epoch: int, batch_idx: int, total_batches: int, loss_val: float) -> None:
    print(f"[{stage}] epoch={epoch} batch={batch_idx}/{total_batches} loss={loss_val:.4f}")


def train_epoch(model, loader, optimizer, loss_fn, device, epoch: int, log_interval: int):
    model.train()
    epoch_loss = 0.0
    total_batches = len(loader)
    for batch_idx, (images, masks) in enumerate(loader, start=1):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, masks)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        if batch_idx % log_interval == 0 or batch_idx == total_batches:
            _log_progress("train", epoch, batch_idx, total_batches, loss.item())
    return epoch_loss / len(loader)


def evaluate(model, loader, loss_fn, device, epoch: int, log_interval: int):
    model.eval()
    epoch_loss = 0.0
    total_batches = len(loader)
    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(loader, start=1):
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = loss_fn(logits, masks)
            epoch_loss += loss.item()
            if batch_idx % log_interval == 0 or batch_idx == total_batches:
                _log_progress("val", epoch, batch_idx, total_batches, loss.item())
    return epoch_loss / len(loader)


@dataclass
class TrainConfig:
    batch_size: int = 16
    img_size: Tuple[int, int] = (256, 256)
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    val_split: float = 0.1
    num_workers: int = 0
    log_interval: int = 20


def main():
    config = TrainConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training SimpleSegNet on {device}")

    train_loader, val_loader = create_dataloaders(
        batch_size=config.batch_size,
        img_size=config.img_size,
        val_split=config.val_split,
        num_workers=config.num_workers,
    )

    model = SimpleSegNet().to(device)

    def loss_fn(logits, targets):
        return dice_loss(logits, targets)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    ckpt_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    best_val = float("inf")
    for epoch in range(1, config.epochs + 1):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            epoch,
            config.log_interval,
        )
        val_loss = evaluate(
            model,
            val_loader,
            loss_fn,
            device,
            epoch,
            config.log_interval,
        )

        print(f"Epoch {epoch}/{config.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            ckpt_path = os.path.join(ckpt_dir, "simple_cnn_best.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> Saved new best model to {ckpt_path}")

        # Always save latest checkpoint for quick resume
        latest_path = os.path.join(ckpt_dir, "simple_cnn_latest.pth")
        torch.save(model.state_dict(), latest_path)

    print("Training finished.")


if __name__ == "__main__":
    main()
