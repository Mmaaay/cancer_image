import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================
# Update this path to point to your 'train' folder
BASE_PATH = "dataset/train" 

def load_and_normalize_image(path):
    """
    Loads a 16-bit MRI image and normalizes it to 8-bit for display.
    MRI images are often 16-bit (dark), so we stretch the contrast.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    
    # Avoid division by zero
    if img.max() == img.min():
        return img
        
    # Min-Max Normalization to stretch values between 0-255
    img = img.astype(float)
    img = (img - img.min()) / (img.max() - img.min())
    img = (img * 255).astype(np.uint8)
    return img

def visualize_scan():
    # 1. Find the first available Case and Day folder automatically
    # Pattern: train/caseXXX/caseXXX_dayYY/scans/*.png
    search_pattern = os.path.join(BASE_PATH, "case*", "case*_day*", "scans", "*.png")
    all_files = sorted(glob.glob(search_pattern))

    if not all_files:
        print(f"No images found in {BASE_PATH}. Please check your path.")
        return

    # Extract the directory of the first file found to get one specific scan session
    first_file_dir = os.path.dirname(all_files[0])
    
    # Get all slices for JUST this specific case and day
    scan_files = sorted(glob.glob(os.path.join(first_file_dir, "*.png")))
    
    print(f"Found Case Folder: {first_file_dir}")
    print(f"Total slices in this scan: {len(scan_files)}")

    # ==========================================
    # PART 1: Show 5 Distinct Slices
    # ==========================================
    print("\nDisplaying 5 slices from top to bottom...")
    
    # Pick 5 evenly spaced indices (e.g., 0, 30, 60, 90, 120)
    indices = np.linspace(0, len(scan_files) - 1, 5, dtype=int)
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    
    for i, idx in enumerate(indices):
        img_path = scan_files[idx]
        img = load_and_normalize_image(img_path)
        
        # Get filename for title (e.g., slice_0001)
        fname = os.path.basename(img_path)
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"Index {idx}\n{fname}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

    # ==========================================
    # PART 2: Combine All Slices (3D Projection)
    # ==========================================
    print("\nGenerating 3D Maximum Intensity Projection...")
    
    # Load all images into a 3D array
    slices = []
    for path in scan_files:
        img = load_and_normalize_image(path)
        slices.append(img)
    
    volume = np.array(slices)

    # Maximum Intensity Projection (maximumIntensityProjection)
    maximumIntensityProjection = np.max(volume, axis=0)
    plt.figure(figsize=(10, 10))
    plt.imshow(maximumIntensityProjection, cmap='gray')
    plt.title(f"Maximum Intensity Projection (Combined {len(scan_files)} slices)")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    visualize_scan()