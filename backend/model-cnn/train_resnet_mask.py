import os
import sys
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import models

sys.path.append(os.path.join(os.path.abspath(os.path.dirname(__file__)), ".."))
from dataset import CancerDataset  # pylint: disable=wrong-import-position



class DecoderBlock(nn.Module):
    """Upsample + concat skip + conv block."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        #Reusable decoder block with upsampling and skip connections
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        #The decoder block having a conv2d , norm , relu 
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        #Forward method for decoder block
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNetSegNet(nn.Module):
    """Lightweight decoder head on top of a ResNet encoder."""

    def __init__(self, num_classes: int = 3, backbone: str = "resnet18", pretrained: bool = True) -> None:
        super().__init__()
        resnet_fn = getattr(models, backbone)
        weights = "IMAGENET1K_V1" if pretrained else None
        resnet = resnet_fn(weights=weights)

        # Adapt first conv to single-channel input if pretrained weights exist
        if resnet.conv1.weight.shape[1] != 1:
            with torch.no_grad():
                weight = resnet.conv1.weight.data
                resnet.conv1.weight = nn.Parameter(weight.mean(dim=1, keepdim=True))

        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
        )
        self.pool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.center = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 32)

        self.final_up = nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2)
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem(x)            # 64, H/2
        s2 = self.layer1(self.pool(s1))  # 64, H/4
        s3 = self.layer2(s2)         # 128, H/8
        s4 = self.layer3(s3)         # 256, H/16
        b = self.layer4(s4)          # 512, H/32
        b = self.center(b)

        x = self.dec4(b, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        x = self.final_up(x)
        return self.head(x)


# ============================================================================
# Training utilities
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


def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total = 0.0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, masks)
        loss.backward()
        optimizer.step()

        total += loss.item()
    return total / len(loader)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = loss_fn(logits, masks)
            total += loss.item()
    return total / len(loader)


@dataclass
class TrainConfig:
    batch_size: int = 4
    img_size: Tuple[int, int] = (256, 256)
    epochs: int = 8
    lr: float = 5e-4
    weight_decay: float = 1e-5
    val_split: float = 0.1
    num_workers: int = 0
    backbone: str = "resnet18"
    pretrained: bool = True


def main():
    config = TrainConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training ResNetSegNet ({config.backbone}) on {device}")

    train_loader, val_loader = create_dataloaders(
        batch_size=config.batch_size,
        img_size=config.img_size,
        val_split=config.val_split,
        num_workers=config.num_workers,
    )

    model = ResNetSegNet(num_classes=3, backbone=config.backbone, pretrained=config.pretrained).to(device)
    bce = nn.BCEWithLogitsLoss()

    def loss_fn(logits, targets):
        return bce(logits, targets) + 0.5 * dice_loss(logits, targets)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    ckpt_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    best_val = float("inf")
    for epoch in range(1, config.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss = evaluate(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch}/{config.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(ckpt_dir, "resnet_mask_best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"  -> Saved new best model to {best_path}")

        latest = os.path.join(ckpt_dir, "resnet_mask_latest.pth")
        torch.save(model.state_dict(), latest)

    print("Training finished.")


if __name__ == "__main__":
    main()
