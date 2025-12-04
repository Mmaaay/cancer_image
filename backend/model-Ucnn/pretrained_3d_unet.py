import os
import sys
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset, random_split
import segmentation_models_pytorch as smp
from monai.networks.nets import UNet as MonaiUNet

try:  # MONAI <= 1.3 ships without download_checkpoint helper
	from monai.apps import download_checkpoint as monai_download_checkpoint
except Exception:  # pragma: no cover - optional dependency
	monai_download_checkpoint = None

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset import CancerDataset  # noqa: E402


def calculate_dice(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
	"""Compute multilabel Dice score for 3D tensors."""
	pred = torch.sigmoid(pred)
	pred = (pred > threshold).float()

	intersection = (pred * target).sum(dim=(2, 3, 4))
	union = pred.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))

	dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
	return dice.mean().item()


class SliceToVolumeDataset(Dataset):
	"""Wrap the existing 2D dataset and expose each slice as a 1-depth volume."""

	def __init__(self, base_dataset: Dataset):
		self.base_dataset = base_dataset

	def __len__(self) -> int:
		return len(self.base_dataset)

	def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
		image, mask = self.base_dataset[idx]
		image = image.float().unsqueeze(1)  # (C, D=1, H, W)
		mask = mask.float().unsqueeze(1)    # (classes, D=1, H, W)
		return image, mask


def build_pretrained_unet3d(device: torch.device) -> torch.nn.Module:
	"""Load MONAI's pretrained 3D UNet (Spleen bundle) and adapt to 3 classes."""
	model = MonaiUNet(
		spatial_dims=3,
		in_channels=1,
		out_channels=3,
		channels=(32, 64, 128, 256, 512),
		# Keep depth (D) resolution constant, downsample only H/W to avoid cat mismatches
		strides=((1, 2, 2), (1, 2, 2), (1, 2, 2), (1, 2, 2)),
		num_res_units=2,
		norm='instance',
	).to(device)

	checkpoint_root = os.path.join(os.path.dirname(__file__), "monai_checkpoints")
	os.makedirs(checkpoint_root, exist_ok=True)
	checkpoint_path = None

	if monai_download_checkpoint is not None:
		try:
			checkpoint_path = monai_download_checkpoint(
				model_name="spleen_ct_segmentation",
				bundle_dir=checkpoint_root,
				progress=True,
			)
		except Exception as exc:  # pragma: no cover - optional helper
			print(f"Warning: MONAI checkpoint helper failed ({exc}). Trying direct download...")

	if checkpoint_path is None:
		checkpoint_path = os.path.join(checkpoint_root, "spleen_ct_segmentation.pt")
		if not os.path.exists(checkpoint_path):
			bundle_url = "https://github.com/Project-MONAI/model-zoo/releases/download/hosting_storage_v1/spleen_ct_segmentation_script.pt"
			try:
				print("Downloading MONAI spleen checkpoint via torch.hub...")
				torch.hub.download_url_to_file(bundle_url, checkpoint_path, progress=True)
			except Exception as exc:  # pragma: no cover - best-effort download
				print(f"Warning: direct download failed ({exc}). Training from scratch.")
				checkpoint_path = None

	if checkpoint_path and os.path.exists(checkpoint_path):
		try:
			weights = torch.load(checkpoint_path, map_location=device)
			if "state_dict" in weights:
				weights = weights["state_dict"]
			clean_state = {k.replace("model.", "").replace("module.", ""): v for k, v in weights.items()}
			missing, unexpected = model.load_state_dict(clean_state, strict=False)
			print("Loaded MONAI pretrained weights:")
			print(f"  missing keys: {len(missing)} | unexpected keys: {len(unexpected)}")
		except Exception as exc:
			print(f"Warning: could not load pretrained weights ({exc}). Training from scratch.")

	return model


def train():
	base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
	csv_file = os.path.join(base_dir, "dataset", "train.csv")
	root_dir = os.path.join(base_dir, "dataset", "train")
	checkpoint_dir = os.path.join(os.path.dirname(__file__), "3d_model_checkpoints")
	os.makedirs(checkpoint_dir, exist_ok=True)

	BATCH_SIZE = 24  # larger batch to leverage available GPU memory
	EPOCHS = 20
	LR = 1e-3
	VALIDATION_SPLIT = 0.2
	DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	AMP_ENABLED = DEVICE.type == "cuda"

	if not os.path.exists(root_dir):
		print(f"Error: {root_dir} does not exist.")
		return

	try:
		base_dataset = CancerDataset(csv_file=csv_file, root_dir=root_dir, img_size=(256, 256))
		dataset = SliceToVolumeDataset(base_dataset)
		print(f"Full dataset size: {len(dataset)}")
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
	n_train_steps = len(train_loader)
	n_val_steps = len(val_loader)

	model = build_pretrained_unet3d(DEVICE)

	loss_fn = smp.losses.DiceLoss(mode='multilabel', from_logits=True)
	optimizer = torch.optim.Adam(model.parameters(), lr=LR)
	scaler = torch.cuda.amp.GradScaler(enabled=AMP_ENABLED)

	best_val_dice = 0.0

	print(f"Starting 3D training on {DEVICE} (AMP={'ON' if AMP_ENABLED else 'OFF'})...")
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

			step_loss = loss.item()
			step_dice = calculate_dice(outputs.detach(), masks)
			train_loss += step_loss
			train_dice += step_dice

			if (i + 1) % 10 == 0 or (i + 1) == n_train_steps:
				print(
					f"Epoch [{epoch + 1}/{EPOCHS}], Step [{i + 1}/{n_train_steps}], "
					f"Loss: {step_loss:.4f}, Dice: {step_dice:.4f}"
				)

		avg_train_loss = train_loss / len(train_loader)
		avg_train_dice = train_dice / len(train_loader)

		model.eval()
		val_loss = 0.0
		val_dice = 0.0

		with torch.no_grad():
			for j, (images, masks) in enumerate(val_loader):
				images = images.to(DEVICE)
				masks = masks.to(DEVICE)

				outputs = model(images)
				loss = loss_fn(outputs, masks)

				step_loss = loss.item()
				step_dice = calculate_dice(outputs, masks)
				val_loss += step_loss
				val_dice += step_dice

				if (j + 1) % 5 == 0 or (j + 1) == n_val_steps:
					print(
						f"    Val Step [{j + 1}/{n_val_steps}], Loss: {step_loss:.4f}, Dice: {step_dice:.4f}"
					)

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
