import os
import sys
from typing import Optional

import torch
from torch.utils.data import DataLoader, Subset

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEST_CSV = os.path.join(BASE_DIR, "dataset", "test.csv")
TEST_ROOT = os.path.join(BASE_DIR, "dataset", "test")
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "25d_model_checkpoints", "best_model.pth")

STACK_DEPTH = 5
BATCH_SIZE = 32
NUM_WORKERS = 0
THRESHOLD = 0.5
SAMPLE_LIMIT: Optional[int] = None

sys.path.append(BASE_DIR)
from dataset import CancerDataset  # noqa: E402

sys.path.append(os.path.dirname(__file__))
from pretrained_25d_unet import MultiSliceDataset  # noqa: E402
import segmentation_models_pytorch as smp


def dice_per_batch(outputs: torch.Tensor, masks: torch.Tensor, threshold: float) -> torch.Tensor:
    probs = torch.sigmoid(outputs)
    preds = (probs > threshold).float()
    intersection = (preds * masks).sum(dim=(2, 3))
    union = preds.sum(dim=(2, 3)) + masks.sum(dim=(2, 3))
    return (2.0 * intersection + 1e-6) / (union + 1e-6)


def build_loader(csv_path: str, root_path: str) -> DataLoader:
    base_dataset = CancerDataset(csv_file=csv_path, root_dir=root_path)
    dataset = MultiSliceDataset(base_dataset, stack_depth=STACK_DEPTH)
    if SAMPLE_LIMIT is not None:
        indices = torch.arange(min(len(dataset), SAMPLE_LIMIT)).tolist()
        dataset = Subset(dataset, indices)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


def load_model(device: torch.device) -> torch.nn.Module:
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=STACK_DEPTH,
        classes=3,
    )
    state = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def main() -> None:
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")
    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError(f"Test CSV not found: {TEST_CSV}")
    if not os.path.isdir(TEST_ROOT):
        raise FileNotFoundError(f"Test root directory not found: {TEST_ROOT}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating 2.5D model on {device}...")
    print(f"  CSV:  {TEST_CSV}")
    print(f"  Root: {TEST_ROOT}")

    loader = build_loader(TEST_CSV, TEST_ROOT)
    model = load_model(device)

    per_class_sum = torch.zeros(3, device=device)
    sample_count = 0

    with torch.no_grad():
        for step, (images, masks) in enumerate(loader, start=1):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            batch_dice = dice_per_batch(outputs, masks, THRESHOLD)
            per_class_sum += batch_dice.sum(dim=0)
            sample_count += batch_dice.shape[0]

            if step % 25 == 0 or step == len(loader):
                avg_batch_dice = batch_dice.mean().item()
                print(f"Step [{step}/{len(loader)}] Dice: {avg_batch_dice:.4f}")

    if sample_count == 0:
        print("Dataset empty, nothing to evaluate.")
        return

    per_class_dice = (per_class_sum / sample_count).cpu().tolist()
    overall_dice = sum(per_class_dice) / len(per_class_dice)

    class_names = ["large_bowel", "small_bowel", "stomach"]
    print("\n2.5D Evaluation Summary:")
    for name, score in zip(class_names, per_class_dice):
        print(f"  {name:>12}: {score:.4f}")
    print(f"  Overall Dice: {overall_dice:.4f}")


if __name__ == "__main__":
    main()
