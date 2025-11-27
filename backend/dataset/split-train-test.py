###ONE TIME RUN
import os
import random
import glob
import shutil

def split_train_test(dataset_dir, train_ratio=0.8):
    """
    Splits the dataset into training and testing sets based on the given ratio.
    
    Parameters:
    - dataset_dir: Path to the dataset directory containing case folders.
    - train_ratio: Proportion of data to be used for training (default is 0.8).
    """
    case_dirs = [d for d in glob.glob(os.path.join(dataset_dir, "case*")) if os.path.isdir(d)]
    
    random.shuffle(case_dirs)
    
    split_index = int(len(case_dirs) * train_ratio)
    
    train_cases = case_dirs[:split_index]
    test_cases = case_dirs[split_index:]
    
    train_dir = dataset_dir
    test_dir = os.path.join(os.path.dirname(dataset_dir), "test")
    os.makedirs(test_dir, exist_ok=True)
    
    for case in test_cases:
        shutil.move(case, test_dir)
    
    print(f"Dataset split completed: {len(train_cases)} cases in train, {len(test_cases)} cases in test.")


dataset_directory = "train"  
split_train_test(dataset_directory, train_ratio=0.8)