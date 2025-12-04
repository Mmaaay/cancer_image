import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset, random_split
import segmentation_models_pytorch as smp

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dataset import CancerDataset  # noqa: E402


def calculate_dice(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float()

    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))

    dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
    return dice.mean().item()


class MultiSliceDataset(Dataset):
    """Wrap CancerDataset to expose k-slice stacks (2.5D input)."""

    def __init__(self, base_dataset: CancerDataset, stack_depth: int = 5):
        if stack_depth % 2 == 0:
            raise ValueError("stack_depth must be odd to have a center slice")

        self.base = base_dataset
        self.stack_depth = stack_depth
        self.half = stack_depth // 2

        self.case_to_ids: Dict[str, List[str]] = defaultdict(list)
        self.id_to_idx: Dict[str, int] = {}
        self.id_to_pos: Dict[str, int] = {}
        self._prepare_groups()

    def _prepare_groups(self) -> None:
        for idx, img_id in enumerate(self.base.ids):
            case_day = img_id.rsplit("_slice_", 1)[0]
            self.case_to_ids[case_day].append(img_id)
            self.id_to_idx[img_id] = idx

        for case_day, ids in self.case_to_ids.items():
            ids.sort(key=lambda x: int(x.split("_slice_")[1]))
            for pos, img_id in enumerate(ids):
                self.id_to_pos[img_id] = pos

    def __len__(self) -> int:
        return len(self.base)

    def _get_neighbor_id(self, center_id: str, offset: int) -> str:
        case_day = center_id.rsplit("_slice_", 1)[0]
        slice_ids = self.case_to_ids[case_day]
        center_pos = self.id_to_pos[center_id]
        neighbor_pos = min(max(center_pos + offset, 0), len(slice_ids) - 1)
        return slice_ids[neighbor_pos]

    def __getitem__(self, idx: int):
        center_id = self.base.ids[idx]
        center_image, mask = self.base[idx]

        channels = []
        for offset in range(-self.half, self.half + 1):
            neighbor_id = self._get_neighbor_id(center_id, offset)
            neighbor_idx = self.id_to_idx[neighbor_id]
            if neighbor_idx == idx:
                neighbor_image = center_image
            else:
                neighbor_image, _ = self.base[neighbor_idx]
            channels.append(neighbor_image)

        stacked = torch.cat(channels, dim=0)  # (stack_depth, H, W)
        return stacked, mask.float()


def train():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_file = os.path.join(base_dir, "dataset", "train.csv")
    root_dir = os.path.join(base_dir, "dataset", "train")
    checkpoint_dir = os.path.join(os.path.dirname(__file__), "25d_model_checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    if not os.path.exists(root_dir):
        print(f"Error: {root_dir} does not exist.")
        return

    STACK_DEPTH = 5
    BATCH_SIZE = 24
    EPOCHS = 15
    LR = 1e-3
    VALIDATION_SPLIT = 0.2
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    AMP_ENABLED = DEVICE.type == "cuda"

    try:
        base_dataset = CancerDataset(csv_file=csv_file, root_dir=root_dir)
        dataset = MultiSliceDataset(base_dataset, stack_depth=STACK_DEPTH)
        print(f"Full dataset size: {len(dataset)} (stack depth={STACK_DEPTH})")
    except Exception as exc:
        print(f"Error initializing dataset: {exc}")
        return

    if len(dataset) == 0:
        print("Dataset is empty. Check if images exist in the directory.")
        return

    val_size = max(1, int(len(dataset) * VALIDATION_SPLIT))
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    print(f"Train: {len(train_dataset)}, Validation: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=STACK_DEPTH,
        classes=3,
    ).to(DEVICE)

    loss_fn = smp.losses.DiceLoss(mode='multilabel', from_logits=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler(enabled=AMP_ENABLED)

    best_val_dice = 0.0

    print(f"Starting 2.5D training on {DEVICE} (AMP={'ON' if AMP_ENABLED else 'OFF'})...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        train_dice = 0.0

        for i, (images, masks) in enumerate(train_loader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=AMP_ENABLED):
                outputs = model(images)
                loss = loss_fn(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            train_dice += calculate_dice(outputs.detach(), masks)

            if (i + 1) % 10 == 0:
                print(f"Epoch [{epoch + 1}/{EPOCHS}], Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)
        avg_train_dice = train_dice / len(train_loader)

        model.eval()
        val_loss = 0.0
        val_dice = 0.0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                outputs = model(images)
                loss = loss_fn(outputs, masks)

                val_loss += loss.item()
                val_dice += calculate_dice(outputs, masks)

        avg_val_loss = val_loss / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Dice: {avg_train_dice:.4f}")
        print(f"  Val Loss:   {avg_val_loss:.4f}, Val Dice:   {avg_val_dice:.4f}")

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best_model.pth"))
            print(f"  New best model saved! Val Dice: {avg_val_dice:.4f}")

        torch.save(model.state_dict(), os.path.join(checkpoint_dir, f"model_epoch_{epoch + 1}.pth"))
        print(f"  Checkpoint saved: model_epoch_{epoch + 1}.pth\n")

    print(f"Training complete! Best Val Dice: {best_val_dice:.4f}")


if __name__ == "__main__":
    train()
