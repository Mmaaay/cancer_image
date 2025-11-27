import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class CancerDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None, img_size=(256, 256)):
        self.df = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.img_size = img_size
        
        # Group by id to get all classes for one image
        self.ids = self.df['id'].unique()
        
        # Create a mapping from id to file path
        self.file_paths = {}
        self._prepare_file_paths()
        
        # Filter ids to only those that exist
        self.ids = [id for id in self.ids if id in self.file_paths]

    def _prepare_file_paths(self):
        # Walk through the directory to find all image files
        for root, dirs, files in os.walk(self.root_dir):
            for file in files:
                if file.endswith(".png"):
                    # Extract components from filename
                    # Format: slice_0001_266_266_1.50_1.50.png
                    parts = file.split("_")
                    slice_num = parts[1]
                    
                    # Construct the ID from the path
                    # Path: .../case101/case101_day20/scans/slice_...
                    path_parts = root.split(os.sep)
                    # Assuming structure: .../caseXXX/caseXXX_dayYY/scans
                    if len(path_parts) >= 2:
                        case_day = path_parts[-2] # case101_day20
                        
                        # ID format: case123_day20_slice_0001
                        # Note: slice number in filename is 0001, in ID it matches
                        file_id = f"{case_day}_slice_{slice_num}"
                        self.file_paths[file_id] = os.path.join(root, file)

    def rle_decode(self, mask_rle, shape):
        '''
        mask_rle: run-length as string formated (start length)
        shape: (height,width) of array to return 
        Returns numpy array, 1 - mask, 0 - background
        '''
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

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        
        # Get image path
        img_path = self.file_paths.get(img_id)
        
        # If image not found (might be in test set or missing), skip or handle
        # For now, let's assume we only iterate over IDs that exist in our train folder
        if img_path is None:
            # Fallback or error. 
            # In a real scenario, we might filter self.ids to only include those we found files for.
            # Let's try to find it dynamically if _prepare_file_paths missed it or just return zeros
            # But better to filter ids in __init__
            raise FileNotFoundError(f"Image for ID {img_id} not found")

        # Load image
        # Filename format: slice_0001_266_266_1.50_1.50.png
        # We need height and width from filename to decode RLE correctly
        filename = os.path.basename(img_path)
        parts = filename.replace(".png", "").split("_")
        h, w = int(parts[2]), int(parts[3])
        
        image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        # Image might be 16-bit grayscale or 8-bit. 
        # Usually medical images are 16-bit. PNGs here might be 16-bit.
        # We usually normalize to 0-1 or 0-255.
        
        if image is None:
             raise FileNotFoundError(f"Failed to load image at {img_path}")

        # Resize image
        image = cv2.resize(image, self.img_size, interpolation=cv2.INTER_LINEAR)

        # Normalize image
        image = image.astype(np.float32)
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)
        image = np.expand_dims(image, axis=0) # (1, H, W)

        # Get masks
        # There are 3 classes: large_bowel, small_bowel, stomach
        classes = ['large_bowel', 'small_bowel', 'stomach']
        masks = []
        
        subset = self.df[self.df['id'] == img_id]
        
        for c in classes:
            rle = subset[subset['class'] == c]['segmentation'].values
            if len(rle) > 0:
                mask = self.rle_decode(rle[0], (h, w))
            else:
                mask = np.zeros((h, w), dtype=np.uint8)
            
            # Resize mask
            mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)
            masks.append(mask)
            
        mask = np.stack(masks, axis=0) # (3, H, W)
        
        if self.transform:
            # Apply transforms if any
            # Note: albumentations expects (H, W, C) usually, need to adapt if using it
            pass
            
        return torch.from_numpy(image), torch.from_numpy(mask).float()
