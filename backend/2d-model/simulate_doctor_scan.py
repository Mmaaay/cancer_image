import torch
import segmentation_models_pytorch as smp
import os
import glob
import cv2
import numpy as np
import argparse
import time

def load_best_model(device, base_dir):
    # Find latest model in current dir or models subdir
    model_files = glob.glob(os.path.join(base_dir, "model_epoch_*.pth"))
    if not model_files:
        model_files = glob.glob(os.path.join(base_dir, "models", "model_epoch_*.pth"))
    
    if not model_files:
        raise FileNotFoundError("No model checkpoints found.")
        
    latest_model = max(model_files, key=os.path.getctime)
    print(f"Loading model: {latest_model}")
    
    model = smp.Unet(
        encoder_name="resnet34",        
        encoder_weights=None,
        in_channels=1,                  
        classes=3,                      
    )
    
    model.load_state_dict(torch.load(latest_model, map_location=device))
    model.to(device)
    model.eval()
    return model

def preprocess_image(image_path, target_size=(256, 256)):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    
    img_resized = cv2.resize(img, target_size)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0)
    
    return img, img_tensor

def get_sorted_slices(case_dir):
    # Find all png files
    files = glob.glob(os.path.join(case_dir, "*.png"))
    
    # Helper to extract slice number
    def get_slice_num(filepath):
        filename = os.path.basename(filepath)
        # Format: slice_0001_266_266_1.50_1.50.png
        try:
            parts = filename.split("_")
            return int(parts[1])
        except:
            return 0

    # Sort by slice number
    sorted_files = sorted(files, key=get_slice_num)
    return sorted_files

def create_overlay(image, pred_mask):
    # image: (H, W) uint8
    # pred_mask: (3, H, W) float 0-1
    
    h, w = image.shape
    
    # Convert grayscale to BGR for coloring
    image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # Colors for classes (B, G, R)
    colors = [
        (0, 0, 255),   # Class 1: Red (Large Bowel)
        (0, 255, 0),   # Class 2: Green (Small Bowel)
        (255, 0, 0)    # Class 3: Blue (Stomach)
    ]
    
    class_names = ["Large Bowel", "Small Bowel", "Stomach"]
    detected_classes = []

    overlay = np.zeros_like(image_bgr)
    
    for i in range(3):
        mask = pred_mask[i]
        mask_resized = cv2.resize(mask, (w, h))
        binary_mask = mask_resized > 0.5
        
        if binary_mask.any():
            detected_classes.append(class_names[i])
            
            # Create colored mask
            color_mask = np.zeros_like(image_bgr)
            color_mask[binary_mask] = colors[i]
            
            # Add to overlay
            overlay = cv2.add(overlay, color_mask)
            
    # Blend original and overlay
    # result = alpha * image + beta * overlay + gamma
    result = cv2.addWeighted(image_bgr, 1.0, overlay, 0.5, 0)
    
    return result, detected_classes

def simulate_scan(case_path):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    print("Initializing Medical Scan Simulation...")
    try:
        model = load_best_model(DEVICE, BASE_DIR)
    except Exception as e:
        print(e)
        return

    # If user provided a specific 'scans' folder or just the case folder
    if os.path.exists(os.path.join(case_path, "scans")):
        scan_dir = os.path.join(case_path, "scans")
    else:
        scan_dir = case_path

    slices = get_sorted_slices(scan_dir)
    if not slices:
        print(f"No image slices found in {scan_dir}")
        return

    print(f"Loaded {len(slices)} slices. Starting simulation...")
    print("Press 'q' to quit, 'space' to pause/resume.")

    window_name = "Medical AI Assistant - Scan Analysis"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 800)

    paused = False
    i = 0
    while i < len(slices):
        if not paused:
            slice_path = slices[i]
            original, tensor = preprocess_image(slice_path)
            
            if original is None:
                i += 1
                continue

            # Predict
            with torch.no_grad():
                tensor = tensor.to(DEVICE)
                output = model(tensor)
                output = torch.sigmoid(output)
                pred_mask = output.squeeze(0).cpu().numpy()

            # Create visualization
            result_img, detected = create_overlay(original, pred_mask)

            # Add UI elements
            # Top bar
            cv2.rectangle(result_img, (0, 0), (result_img.shape[1], 40), (0, 0, 0), -1)
            text = f"Slice: {i+1}/{len(slices)} | File: {os.path.basename(slice_path)}"
            cv2.putText(result_img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Bottom bar for detections
            if detected:
                cv2.rectangle(result_img, (0, result_img.shape[0]-40), (result_img.shape[1], result_img.shape[0]), (0, 0, 0), -1)
                det_text = "DETECTED: " + ", ".join(detected)
                cv2.putText(result_img, det_text, (10, result_img.shape[0]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow(window_name, result_img)
            i += 1

        # Handle key presses
        key = cv2.waitKey(100) & 0xFF # 100ms delay = 10 fps
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
        
        # If paused, don't increment i, just keep showing current frame (or wait for key)
        if paused:
            # Wait indefinitely until key press
            key = cv2.waitKey(0) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                paused = not paused

    cv2.destroyAllWindows()
    print("Simulation complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate a doctor scanning through patient images")
    parser.add_argument("case_path", type=str, help="Path to the patient case folder (e.g., case101_day20)")
    args = parser.parse_args()
    
    simulate_scan(args.case_path)
