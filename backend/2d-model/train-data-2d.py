import torch
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset import CancerDataset

def train():
    # Hyperparameters ele ben7otaha , batch size da taba3 el gpu, 5 epochs kda 3ady , learning rate 0.001
    BATCH_SIZE = 32
    EPOCHS = 5
    LR = 1e-3
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Paths
    # De pathes el files ele feha el dataset, BASE da byb2a ele feha file da,
    # w ROOT_DIR da hyb2a feha el images , w CSV_FILE ele feeh el annotations w masks 
    #EZAYYY ?? --> bos ya sidi, el csv feeh 
    #id --> unique identifier for each image , class --> class label (bowel , stomach, etc...), segmentation --> RLE encoded mask 
    #EIH DA ?? --> RUN LENGTH ENCODER , baseeet awi, msla  (28094 3 28358 7 28623 9 28889 ..), roo7 le pixel coordinates 28,094 b3d kda 3 pixels white, b3d kda 28358 w 7 white ..

    BASE_DIR = os.path.join(os.path.dirname(__file__) , '..')
    ROOT_DIR = os.path.join(BASE_DIR, "dataset", "train")
    CSV_FILE = os.path.join(BASE_DIR, "dataset", "train.csv")
    
    if not os.path.exists(ROOT_DIR):
        print(f"Error: {ROOT_DIR} does not exist.")
        return

    # Dataset and DataLoader
    try:
        dataset = CancerDataset(csv_file=CSV_FILE, root_dir=ROOT_DIR)
        print(f"Dataset size: {len(dataset)}")
    except Exception as e:
        print(f"Error initializing dataset: {e}")
        return

    if len(dataset) == 0:
        print("Dataset is empty. Check if images exist in the directory.")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # Model
    model = smp.Unet(
        encoder_name="resnet34",        
        encoder_weights="imagenet",     
        in_channels=1,                  
        classes=3,                      
    )

    model.to(DEVICE)
    
    # Loss and Optimizer
    # mode='multilabel' treats each channel independently (sigmoid activation applied internally if from_logits=True)
    loss_fn = smp.losses.DiceLoss(mode='multilabel', from_logits=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    # Training Loop
    print(f"Starting training on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for i, (images, masks) in enumerate(dataloader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if (i + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}], Step [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}")
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] Average Loss: {epoch_loss/len(dataloader):.4f}")
        
        # Save checkpoint
        torch.save(model.state_dict(), f"model_epoch_{epoch+1}.pth")
        print(f"Model saved: model_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train()
