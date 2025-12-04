import argparse
import os
import sys

import torch
import torch.nn as nn

sys.path.append(os.path.join(os.path.abspath(os.path.dirname(__file__)), ".."))

from train_resnet_mask import ResNetSegNet, TrainConfig, create_dataloaders, dice_loss  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ResNetSegNet checkpoints.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "checkpoints", "resnet_mask_best.pth"),
        help="Path to checkpoint file.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--img-size", type=int, nargs=2, default=None)
    parser.add_argument("--val-split", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--backbone", type=str, default=None, help="Backbone override (e.g., resnet34).")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights when building model.")
    return parser.parse_args()


def dice_metric(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    intersection = torch.sum(preds * targets, dim=(0, 2, 3))
    union = torch.sum(preds, dim=(0, 2, 3)) + torch.sum(targets, dim=(0, 2, 3))
    return (2 * intersection + eps) / (union + eps)


def evaluate(model, loader, device):
    bce = nn.BCEWithLogitsLoss()
    model.eval()
    total_loss = 0.0
    dice_scores = []
    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(loader, start=1):
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = bce(logits, masks) + 0.5 * dice_loss(logits, masks)
            probs = torch.sigmoid(logits)
            dice_scores.append(dice_metric((probs > 0.5).float(), masks).cpu())
            total_loss += loss.item()
            if batch_idx % 10 == 0:
                print(f"Processed {batch_idx}/{len(loader)} batches ...")
    if not dice_scores:
        raise RuntimeError("Validation loader produced no batches.")
    avg_loss = total_loss / len(loader)
    dice_tensor = torch.stack(dice_scores)
    return avg_loss, dice_tensor.mean(dim=0)


def main():
    args = parse_args()
    config = TrainConfig()
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.val_split is not None:
        config.val_split = args.val_split
    if args.num_workers is not None:
        config.num_workers = args.num_workers
    if args.img_size:
        config.img_size = tuple(args.img_size)  # type: ignore
    if args.backbone:
        config.backbone = args.backbone
    if args.no_pretrained:
        config.pretrained = False

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, val_loader = create_dataloaders(
        batch_size=config.batch_size,
        img_size=config.img_size,
        val_split=config.val_split,
        num_workers=config.num_workers,
    )

    model = ResNetSegNet(num_classes=3, backbone=config.backbone, pretrained=config.pretrained).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)

    loss, dice_per_class = evaluate(model, val_loader, device)

    class_names = ["large_bowel", "small_bowel", "stomach"]
    print("\nEvaluation results:")
    print(f"  BCE loss : {loss:.4f}")
    for name, score in zip(class_names, dice_per_class):
        print(f"  Dice-{name}: {score:.4f}")
    print(f"  Mean Dice: {dice_per_class.mean().item():.4f}")


if __name__ == "__main__":
    main()
