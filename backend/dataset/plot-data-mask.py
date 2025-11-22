import os
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================
BASE_PATH = "train"
CSV_PATH = "train.csv"
CASE_ID = "case123"
DAY_ID = "case123_day20"

def rle_decode(mask_rle, shape):
    """
    Decodes run-length encoded segmentation mask string into 2D array
    mask_rle: run-length as string formatted (start length)
    shape: (height, width) of array to return 
    Returns numpy array, 1 - mask, 0 - background
    """
    if pd.isna(mask_rle):
        return np.zeros(shape, dtype=np.uint8)
    
    s = mask_rle.split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0:][::2], s[1:][::2])]
    starts -= 1
    ends = starts + lengths
    img = np.zeros(shape[0]*shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    return img.reshape(shape)

def load_and_normalize_image(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img.max() == img.min():
        return img
    img = img.astype(float)
    img = (img - img.min()) / (img.max() - img.min())
    img = (img * 255).astype(np.uint8)
    return img

def visualize_with_masks():
    # 1. Load Annotations
    if not os.path.exists(CSV_PATH):
        print(f"CSV not found at {CSV_PATH}")
        return
        
    df = pd.read_csv(CSV_PATH)
    
    # 2. Locate Image Files
    case_path = os.path.join(BASE_PATH, CASE_ID, DAY_ID, "scans")
    if not os.path.exists(case_path):
        print(f"Path not found: {case_path}")
        return
        
    all_files = sorted(glob.glob(os.path.join(case_path, "*.png")))
    print(f"Found {len(all_files)} images in {case_path}")
    
    # 3. Select slices to visualize (e.g., slices with annotations)
    # Let's pick a few specific slices we know have data from the CSV snippet or just iterate
    # We'll look for slices around index 75 as seen in the CSV snippet
    
    # Map slice number to filename
    # Filenames are like slice_0001_266_266_1.50_1.50.png
    # We need to extract the slice number (0001) to match with CSV id (case123_day20_slice_0001)
    
    slices_to_show = [66, 68, 70, 75, 77] # Based on the CSV snippet provided
    
    fig, axes = plt.subplots(len(slices_to_show), 4, figsize=(20, 5 * len(slices_to_show)))
    # Columns: Original, Large Bowel, Small Bowel, Stomach
    
    cols = ["Original", "Large Bowel", "Small Bowel", "Stomach"]
    for ax, col in zip(axes[0], cols):
        ax.set_title(col)

    for i, slice_num in enumerate(slices_to_show):
        # Construct ID
        slice_id = f"{DAY_ID}_slice_{slice_num:04d}"
        
        # Find corresponding file
        # We look for a file that starts with slice_{slice_num:04d}
        fname_pattern = f"slice_{slice_num:04d}_*.png"
        found_files = glob.glob(os.path.join(case_path, fname_pattern))
        
        if not found_files:
            print(f"File for slice {slice_num} not found.")
            continue
            
        img_path = found_files[0]
        img = load_and_normalize_image(img_path)
        h, w = img.shape
        
        # Get masks for this slice
        # Filter df for this id
        slice_df = df[df['id'] == slice_id]
        
        # Extract RLEs
        rle_lb = slice_df[slice_df['class'] == 'large_bowel']['segmentation'].values
        rle_sb = slice_df[slice_df['class'] == 'small_bowel']['segmentation'].values
        rle_st = slice_df[slice_df['class'] == 'stomach']['segmentation'].values
        
        rle_lb = rle_lb[0] if len(rle_lb) > 0 else np.nan
        rle_sb = rle_sb[0] if len(rle_sb) > 0 else np.nan
        rle_st = rle_st[0] if len(rle_st) > 0 else np.nan
        
        mask_lb = rle_decode(rle_lb, (h, w))
        mask_sb = rle_decode(rle_sb, (h, w))
        mask_st = rle_decode(rle_st, (h, w))
        
        # Plot Original
        axes[i, 0].imshow(img, cmap='gray')
        axes[i, 0].set_ylabel(f"Slice {slice_num}")
        
        # Plot Masks (Overlay on original for better context, or just mask)
        # Let's show mask overlay
        
        # Large Bowel (Red)
        img_lb = np.stack([img]*3, axis=-1)
        img_lb[mask_lb == 1] = [255, 0, 0] # Red
        axes[i, 1].imshow(img_lb)
        
        # Small Bowel (Green)
        img_sb = np.stack([img]*3, axis=-1)
        img_sb[mask_sb == 1] = [0, 255, 0] # Green
        axes[i, 2].imshow(img_sb)
        
        # Stomach (Blue)
        img_st = np.stack([img]*3, axis=-1)
        img_st[mask_st == 1] = [0, 0, 255] # Blue
        axes[i, 3].imshow(img_st)
        
    plt.tight_layout()
    plt.show()

def visualize_3d_masks():
    print("\nGenerating 3D Maximum Intensity Projection with Masks...")
    
    # 1. Load Annotations
    if not os.path.exists(CSV_PATH):
        print(f"CSV not found at {CSV_PATH}")
        return
    df = pd.read_csv(CSV_PATH)
    
    # 2. Locate Image Files
    case_path = os.path.join(BASE_PATH, CASE_ID, DAY_ID, "scans")
    if not os.path.exists(case_path):
        print(f"Path not found: {case_path}")
        return
        
    all_files = sorted(glob.glob(os.path.join(case_path, "*.png")))
    
    slices = []
    masks_lb = []
    masks_sb = []
    masks_st = []
    
    print(f"Processing {len(all_files)} slices...")
    
    for img_path in all_files:
        # Load Image
        img = load_and_normalize_image(img_path)
        slices.append(img)
        
        # Get Slice ID
        fname = os.path.basename(img_path)
        # fname format: slice_0001_266_266_1.50_1.50.png
        try:
            slice_num = int(fname.split("_")[1])
        except IndexError:
            continue
            
        slice_id = f"{DAY_ID}_slice_{slice_num:04d}"
        
        h, w = img.shape
        
        # Get Masks
        slice_df = df[df['id'] == slice_id]
        
        rle_lb = slice_df[slice_df['class'] == 'large_bowel']['segmentation'].values
        rle_sb = slice_df[slice_df['class'] == 'small_bowel']['segmentation'].values
        rle_st = slice_df[slice_df['class'] == 'stomach']['segmentation'].values
        
        rle_lb = rle_lb[0] if len(rle_lb) > 0 else np.nan
        rle_sb = rle_sb[0] if len(rle_sb) > 0 else np.nan
        rle_st = rle_st[0] if len(rle_st) > 0 else np.nan
        
        masks_lb.append(rle_decode(rle_lb, (h, w)))
        masks_sb.append(rle_decode(rle_sb, (h, w)))
        masks_st.append(rle_decode(rle_st, (h, w)))

    volume = np.array(slices)
    vol_lb = np.array(masks_lb)
    vol_sb = np.array(masks_sb)
    vol_st = np.array(masks_st)
    
    # Create MIPs
    mip_scan = np.max(volume, axis=0)
    mip_lb = np.max(vol_lb, axis=0)
    mip_sb = np.max(vol_sb, axis=0)
    mip_st = np.max(vol_st, axis=0)
    
    # Create RGB Overlay
    # Start with grayscale scan converted to RGB
    rgb_img = np.stack([mip_scan]*3, axis=-1)
    
    # Overlay masks with colors
    # We use a simple overlay where mask pixels replace image pixels
    # Large Bowel: Red
    rgb_img[mip_lb == 1] = [255, 0, 0]
    # Small Bowel: Green
    rgb_img[mip_sb == 1] = [0, 255, 0]
    # Stomach: Blue
    rgb_img[mip_st == 1] = [0, 0, 255]
    
    plt.figure(figsize=(10, 10))
    plt.imshow(rgb_img)
    plt.title(f"3D MIP with Annotations\nRed: Large Bowel, Green: Small Bowel, Blue: Stomach")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    visualize_with_masks()
    visualize_3d_masks()
