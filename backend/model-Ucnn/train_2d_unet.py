import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from torchvision.models import resnet34

sys.path.append(os.path.join(os.path.abspath(os.path.dirname(__file__)) , ".."))
from dataset import CancerDataset


# ============================================================================
# 2D U-Net with SMP ResNet34 Pretrained Weights
# ============================================================================

def conv2d_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Double conv block (SMP style)"""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )


def encoder_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Encoder: MaxPool + Conv"""
    return nn.Sequential(
        nn.MaxPool2d(2),
        conv2d_block(in_ch, out_ch)
    )


def decoder_block(in_ch: int, skip_ch: int, out_ch: int) -> nn.Module:
    """Decoder: Upsample + Concat + Conv"""
    class DecoderBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
            self.conv = conv2d_block(out_ch + skip_ch, out_ch)
        
        def forward(self, x, skip):
            x = self.up(x)
            x = torch.cat([x, skip], dim=1)
            return self.conv(x)
    
    return DecoderBlock()


def build_unet2d_with_smp_weights(in_ch: int = 1, num_classes: int = 3) -> nn.Module:
    """Build 2D U-Net with SMP's pretrained ResNet34 encoder weights"""
    class ResNetUNet2D(nn.Module):
        def __init__(self):
            super().__init__()
            
            # Load SMP model with pretrained weights to extract encoder
            print("Loading SMP Unet with ResNet34 ImageNet weights...")
            smp_model = smp.Unet(
                encoder_name="resnet34",
                encoder_weights="imagenet",
                in_channels=3,  # SMP loads RGB weights first
                classes=num_classes,
            )
            
            # Extract ResNet34 encoder from SMP
            encoder = smp_model.encoder
            
            # Adapt first conv for grayscale (average RGB channels)
            self.firstconv = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                # Average RGB weights to grayscale
                rgb_weights = encoder.conv1.weight.data  # (64, 3, 7, 7)
                self.firstconv.weight.data = rgb_weights.mean(dim=1, keepdim=True)  # (64, 1, 7, 7)
            
            self.firstbn = encoder.bn1
            self.firstrelu = encoder.relu
            self.firstmaxpool = encoder.maxpool
            
            # Use SMP's pretrained ResNet layers
            self.encoder1 = encoder.layer1  # 64 -> 64
            self.encoder2 = encoder.layer2  # 64 -> 128
            self.encoder3 = encoder.layer3  # 128 -> 256
            self.encoder4 = encoder.layer4  # 256 -> 512
            
            # Custom decoder (same as before)
            self.dec1 = decoder_block(512, 256, 256)  # bottleneck + enc3 skip
            self.dec2 = decoder_block(256, 128, 128)  # + enc2 skip
            self.dec3 = decoder_block(128, 64, 64)    # + enc1 skip
            self.dec4 = decoder_block(64, 64, 64)     # + first conv skip
            
            # Final upsampling and output
            self.final_up = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
            self.out = nn.Conv2d(64, num_classes, kernel_size=1)
            
            print("✓ Successfully loaded ImageNet pretrained ResNet34 encoder from SMP")
        
        def forward(self, x):
            # Encoder with skip connections
            x1 = self.firstconv(x)      # 64, H/2, W/2
            x1 = self.firstbn(x1)
            x1 = self.firstrelu(x1)
            
            x2 = self.firstmaxpool(x1)  # 64, H/4, W/4
            x2 = self.encoder1(x2)      # 64, H/4, W/4
            
            x3 = self.encoder2(x2)      # 128, H/8, W/8
            x4 = self.encoder3(x3)      # 256, H/16, W/16
            x5 = self.encoder4(x4)      # 512, H/32, W/32 (bottleneck)
            
            # Decoder with skip connections
            x = self.dec1(x5, x4)       # 256, H/16, W/16
            x = self.dec2(x, x3)        # 128, H/8, W/8
            x = self.dec3(x, x2)        # 64, H/4, W/4
            x = self.dec4(x, x1)        # 64, H/2, W/2
            
    dataloader = create_dataloader(BATCH_SIZE, IMG_SIZE)
    
    # Build model with SMP's pretrained ResNet34 weights
    model = build_unet2d_with_smp_weights(in_ch=1, num_classes=3).to(DEVICE)
    return ResNetUNet2D()


# ============================================================================
# Training
# ============================================================================

def create_dataloader(batch_size: int, img_size: tuple) -> DataLoader:
    base_dir = os.path.join(os.path.abspath(os.path.dirname(__file__)) , "..")
    csv_file = os.path.join(base_dir, "dataset", "train.csv")
    root_dir = os.path.join(base_dir, "dataset", "train")
    
    dataset = CancerDataset(csv_file, root_dir, img_size=img_size)
    print(f"Dataset: {len(dataset)} slices")
    
    if len(dataset) > 0:
        img, mask = dataset[0]
        print(f"Image: {img.shape}, Mask: {mask.shape}")
    
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)


def train():
    path = os.path.join(os.path.abspath(os.path.dirname(__file__)) , "..")
    # Optimal hyperparameters for 2D with 29,840 slices
    BATCH_SIZE = 8
    EPOCHS = 5
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    IMG_SIZE = (256, 256)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Device: {DEVICE}\n")
    
    dataloader = create_dataloader(BATCH_SIZE, IMG_SIZE)
    
    model = build_unet2d(in_ch=1, num_classes=3).to(DEVICE)
    
    # Proven loss combination
    dice_loss_fn = smp.losses.DiceLoss(mode='multilabel', from_logits=True)
    focal_loss_fn = smp.losses.FocalLoss(mode='multilabel', alpha=0.25, gamma=2.0)
    
    def combo_loss(pred, target):
        return dice_loss_fn(pred, target) + 0.5 * focal_loss_fn(pred, target)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    
    # ReduceLROnPlateau works well with large datasets
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=1
    )
    
    print(f"Starting 2D training (batch_size={BATCH_SIZE}, epochs={EPOCHS})...\n")
    
    best_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        
        for i, (images, masks) in enumerate(dataloader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = combo_loss(outputs, masks)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if (i + 1) % 100 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}], Step [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}")
        
        avg_loss = epoch_loss / len(dataloader)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(path, "best_2d_unet.pth"))
            print(f"✓ New best model saved! Loss: {avg_loss:.4f}")
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] Avg Loss: {avg_loss:.4f}, Best: {best_loss:.4f}\n")
        
        scheduler.step(avg_loss)
        
        # Save checkpoint
        checkpoint_path = os.path.join(path, f"manual_2d_unet_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved: {checkpoint_path}\n")
    
    print("Training complete!")


if __name__ == "__main__":
    train()
