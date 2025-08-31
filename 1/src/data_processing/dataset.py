import torch
from torch.utils.data import Dataset
import pandas as pd
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

class BoneAgeDataset(Dataset):
    def __init__(self, csv_file, is_train=True, img_size=300):
        """
        Bone Age Dataset class
        Args:
            csv_file (string): Path to the csv file with annotations.
            is_train (bool): Whether this is training set (for augmentation).
            img_size (int): Target image size.
        """
        self.data_frame = pd.read_csv(csv_file)
        self.is_train = is_train
        self.img_size = img_size
        
        # Training augmentation strategy
        if self.is_train:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, p=0.5),
                A.RandomBrightnessContrast(p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            # Validation/Test transformation
            self.transform = A.Compose([
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # Use column names for safer indexing
        row = self.data_frame.iloc[idx]
        img_name = row['image_path']
        bone_age = row['bone_age']
        male = row['male']
        chronological_age = row['chronological_age']
        
        # Read and preprocess image
        image = cv2.imread(img_name, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not load image: {img_name}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        image = cv2.medianBlur(image, 5)  # Median filter for noise reduction
        
        # Apply transformations
        transformed = self.transform(image=image)
        image = transformed['image']
        
        return {
            'image': image,
            'bone_age': torch.tensor(bone_age, dtype=torch.float32),
            'male': torch.tensor(male, dtype=torch.float32),
            'chronological_age': torch.tensor(chronological_age, dtype=torch.float32)
        }

def create_data_loaders(train_csv, val_csv, batch_size=8, img_size=300, num_workers=4):
    """Create training and validation data loaders"""
    train_dataset = BoneAgeDataset(train_csv, is_train=True, img_size=img_size)
    val_dataset = BoneAgeDataset(val_csv, is_train=False, img_size=img_size)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader