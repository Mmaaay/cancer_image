import os
import sys
from typing import Optional

import torch
from torch.utils.data import DataLoader, Subset

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEST_CSV = os.path.join(BASE_DIR, "dataset", "test.csv")
TEST_ROOT = os.path.join(BASE_DIR, "dataset", "test")
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "3d_model_checkpoints", "best_model.pth")

BATCH_SIZE = 24
NUM_WORKERS = 0
THRESHOLD = 0.5
SAMPLE_LIMIT: Optional[int] = None

sys.path.append(BASE_DIR)
from dataset import CancerDataset  # noqa: E402

sys.path.append(os.path.dirname(__file__))
from pretrained_3d_unet import (  # noqa: E402
    SliceToVolumeDataset,
    build_pretrained_unet3d,
)


def build_eval_loader(
    csv_file: str,
    root_dir: str,
    batch_size: int,
    num_workers: int,
    limit: Optional[int],
) -> DataLoader:
    base_dataset = CancerDataset(csv_file=csv_file, root_dir=root_dir, img_size=(256, 256))
    eval_dataset = SliceToVolumeDataset(base_dataset)

    if limit is not None:
        indices = torch.arange(min(len(eval_dataset), limit)).tolist()
        eval_dataset = Subset(eval_dataset, indices)

    return DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def dice_per_batch(outputs: torch.Tensor, masks: torch.Tensor, threshold: float) -> torch.Tensor:
    probs = torch.sigmoid(outputs)
    preds = (probs > threshold).float()
    intersection = (preds * masks).sum(dim=(2, 3, 4))
    union = preds.sum(dim=(2, 3, 4)) + masks.sum(dim=(2, 3, 4))
    return (2.0 * intersection + 1e-6) / (union + 1e-6)


def evaluate() -> None:
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")
    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError(f"Test CSV not found: {TEST_CSV}")
    if not os.path.isdir(TEST_ROOT):
        raise FileNotFoundError(f"Test root directory not found: {TEST_ROOT}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on {device}...")
    print(f"  CSV:  {TEST_CSV}")
    print(f"  Root: {TEST_ROOT}")

    loader = build_eval_loader(
        csv_file=TEST_CSV,
        root_dir=TEST_ROOT,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        limit=SAMPLE_LIMIT,
    )
    num_classes = 3

    model = build_pretrained_unet3d(device)
    state = torch.load(CHECKPOINT_PATH, map_location=device)
    if "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()

    per_class_sum = torch.zeros(num_classes, device=device)
    sample_count = 0

    with torch.no_grad():
        for step, (images, masks) in enumerate(loader, start=1):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            batch_dice = dice_per_batch(outputs, masks, THRESHOLD)
            per_class_sum += batch_dice.sum(dim=0)
            sample_count += batch_dice.shape[0]

            if step % 10 == 0 or step == len(loader):
                avg_batch_dice = batch_dice.mean().item()
                print(f"Step [{step}/{len(loader)}] Dice: {avg_batch_dice:.4f}")

    if sample_count == 0:
        print("Dataset empty, nothing to evaluate.")
        return

    per_class_dice = (per_class_sum / sample_count).cpu().tolist()
    overall_dice = sum(per_class_dice) / len(per_class_dice)

    class_names = ["large_bowel", "small_bowel", "stomach"]
    print("\nEvaluation Summary:")
    for name, score in zip(class_names, per_class_dice):
        print(f"  {name:>12}: {score:.4f}")
    print(f"  Overall Dice: {overall_dice:.4f}")
    print(f"  Overall Dice: {overall_dice:.4f}")


if __name__ == "__main__":
    evaluate()
