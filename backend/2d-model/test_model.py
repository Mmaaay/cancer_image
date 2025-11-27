import torch
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset import CancerDataset
import glob
import numpy as np

def compute_iou(outputs, masks, threshold=0.5, epsilon=1e-6):
    # outputs: (B, C, H, W)
    # masks: (B, C, H, W)
    outputs = (outputs > threshold).float()
    intersection = (outputs * masks).sum(dim=(1, 2, 3))
    union = outputs.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) - intersection
    iou = (intersection + epsilon) / (union + epsilon)
    return iou.mean().item()

def compute_dice(outputs, masks, threshold=0.5, epsilon=1e-6):
    outputs = (outputs > threshold).float()
    intersection = (outputs * masks).sum(dim=(1, 2, 3))
    dice = (2. * intersection + epsilon) / (outputs.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) + epsilon)
    return dice.mean().item()

def test():
    # Hyperparameters
    BATCH_SIZE = 32
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    BACKEND_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

    # Try to use the 'test' folder created by split-train-test.py
    TEST_DIR = os.path.join(BACKEND_DIR, "dataset", "test")
    CSV_FILE = os.path.join(BACKEND_DIR, "dataset", "train.csv")
    
    if not os.path.exists(TEST_DIR) or len(os.listdir(TEST_DIR)) == 0:
        print(f"Warning: {TEST_DIR} does not exist or is empty. Using 'train' directory for testing (Evaluation on training data).")
        TEST_DIR = os.path.join(BACKEND_DIR, "dataset", "train")
    else:
        print(f"Using test directory: {TEST_DIR}")

    # Find latest model
    model_files = glob.glob(os.path.join(BASE_DIR, "model_epoch_*.pth"))
    if not model_files:
        # Check models folder
        model_files = glob.glob(os.path.join(BASE_DIR, "models", "model_epoch_*.pth"))
    
    if not model_files:
        print("No model checkpoints found.")
        return
        
    # Sort by modification time to get the latest
    latest_model = max(model_files, key=os.path.getctime)
    print(f"Loading model: {latest_model}")

    # Dataset and DataLoader
    try:
        dataset = CancerDataset(csv_file=CSV_FILE, root_dir=TEST_DIR)
        print(f"Test Dataset size: {len(dataset)}")
    except Exception as e:
        print(f"Error initializing dataset: {e}")
        return

    if len(dataset) == 0:
        print("Dataset is empty.")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Model
    model = smp.Unet(
        encoder_name="resnet34",        
        encoder_weights=None, # We are loading weights
        in_channels=1,                  
        classes=3,                      
    )

    try:
        model.load_state_dict(torch.load(latest_model, map_location=DEVICE))
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return

    model.to(DEVICE)
    model.eval()
    
    total_iou = 0
    total_dice = 0
    num_batches = 0
    
    print(f"Starting evaluation on {DEVICE}...")
    
    with torch.no_grad():
        for i, (images, masks) in enumerate(dataloader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            outputs = model(images)
            # Apply sigmoid since model outputs logits
            outputs = torch.sigmoid(outputs)
            
            iou = compute_iou(outputs, masks)
            dice = compute_dice(outputs, masks)
            
            total_iou += iou
            total_dice += dice
            num_batches += 1
            
            if i < 5: # Print details for first 5 batches
                 print(f"Batch {i+1}: IoU: {iou:.4f}, Dice: {dice:.4f}")
            
            if (i + 1) % 10 == 0:
                print(f"Step [{i+1}/{len(dataloader)}], IoU: {iou:.4f}, Dice: {dice:.4f}")

    if num_batches > 0:
        avg_iou = total_iou / num_batches
        avg_dice = total_dice / num_batches
        
        print(f"\nEvaluation Results:")
        print(f"Average IoU: {avg_iou:.4f}")
        print(f"Average Dice Score: {avg_dice:.4f}")
    else:
        print("No batches processed.")

if __name__ == "__main__":
    test()
