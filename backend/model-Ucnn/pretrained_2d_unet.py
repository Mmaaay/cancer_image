import torch
from torch.utils.data import DataLoader, random_split
import segmentation_models_pytorch as smp
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset import CancerDataset


def calculate_dice(pred, target, threshold=0.5):
    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float()
    
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    
    dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
    return dice.mean().item()


def train():
    path = os.path.join(os.path.abspath(os.path.dirname(__file__)), "..")
    
    BATCH_SIZE = 32
    EPOCHS = 5
    LR = 1e-3
    VALIDATION_SPLIT = 0.2
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
    ROOT_DIR = os.path.join(BASE_DIR, "dataset", "train")
    CSV_FILE = os.path.join(BASE_DIR, "dataset", "train.csv")
    
    if not os.path.exists(ROOT_DIR):
        print(f"Error: {ROOT_DIR} does not exist.")
        return

    try:
        full_dataset = CancerDataset(csv_file=CSV_FILE, root_dir=ROOT_DIR)
        print(f"Full dataset size: {len(full_dataset)}")
    except Exception as e:
        print(f"Error initializing dataset: {e}")
        return

    if len(full_dataset) == 0:
        print("Dataset is empty. Check if images exist in the directory.")
        return

    val_size = int(len(full_dataset) * VALIDATION_SPLIT)
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"Train: {len(train_dataset)}, Validation: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    model = smp.Une t(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=1,
        classes=3,
    )
    model.to(DEVICE)
    
    loss_fn = smp.losses.DiceLoss(mode='multilabel', from_logits=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    best_val_dice = 0.0
    
    print(f"Starting training on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        train_dice = 0
        
        for i, (images, masks) in enumerate(train_loader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_dice += calculate_dice(outputs, masks)
            
            if (i + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        avg_train_loss = train_loss / len(train_loader)
        avg_train_dice = train_dice / len(train_loader)
        
        model.eval()
        val_loss = 0
        val_dice = 0
        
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
        
        print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Dice: {avg_train_dice:.4f}")
        print(f"  Val Loss:   {avg_val_loss:.4f}, Val Dice:   {avg_val_dice:.4f}")
        
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), os.path.join(path, "best_model.pth"))
            print(f"  New best model saved! Val Dice: {avg_val_dice:.4f}")
        
        torch.save(model.state_dict(), os.path.join(path, f"model_epoch_{epoch+1}.pth"))
        print(f"  Checkpoint saved: model_epoch_{epoch+1}.pth\n")
    
    print(f"Training complete! Best Val Dice: {best_val_dice:.4f}")


if __name__ == "__main__":
    train()