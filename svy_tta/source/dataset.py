import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from typing import Tuple, List, Dict
import random

class BiovidDataset(Dataset):
    def __init__(self, base_path: str, split: str = 'train', transform=None, is_target: bool = False):
        """
        Args:
            base_path: Path to the source or target data
            split: 'train' or 'val'
            transform: Optional transform to be applied on images
            is_target: Whether this is target data (no train/val split)
        """
        self.base_path = base_path
        self.split = split
        self.is_target = is_target
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
        
        self.samples = []
        self._load_data()
        
    def _load_data(self):
        # Get all subject folders
        subjects = [d for d in os.listdir(self.base_path) 
                   if os.path.isdir(os.path.join(self.base_path, d))]
        
        # For each subject, get all video folders
        for subject in subjects:
            subject_path = os.path.join(self.base_path, subject)
            videos = [d for d in os.listdir(subject_path) 
                     if os.path.isdir(os.path.join(subject_path, d))]
            
            for video in videos:
                video_path = os.path.join(subject_path, video)
                # Get label from folder name
                label = 1 if 'PA4' in video else 0  # 1 for pain, 0 for no pain
                
                # Get all frames in the video and sort them
                frames = [f for f in os.listdir(video_path) 
                         if f.endswith(('.jpg', '.png'))]
                frames.sort()  # Sort frames to maintain temporal order
                
                # Add all frames with their metadata
                for frame in frames:
                    self.samples.append({
                        'path': os.path.join(video_path, frame),
                        'label': label,
                        'subject': subject,
                        'video': video
                    })
        
        # Split into train/val only for source data
        if not self.is_target:
            subjects = list(set(s['subject'] for s in self.samples))
            subjects.sort()  # Sort subjects for deterministic split
            train_subjects = random.sample(subjects, int(len(subjects) * 0.7))
            
            if self.split == 'train':
                self.samples = [s for s in self.samples if s['subject'] in train_subjects]
            else:
                self.samples = [s for s in self.samples if s['subject'] not in train_subjects]
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample['path']).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return {
            'image': image,
            'label': torch.tensor(sample['label'], dtype=torch.long),
            'subject': sample['subject'],
            'video': sample['video']
        }

def get_dataloaders(base_path: str, batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders
    
    Args:
        base_path: Path to the data directory
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for dataloaders
    """
    train_dataset = BiovidDataset(base_path, split='train')
    val_dataset = BiovidDataset(base_path, split='val')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader

class SourceDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
        
        # Organize data by subject
        self.subject_to_indices = {}
        
        for subject in os.listdir(root_dir):
            subject_path = os.path.join(root_dir, subject)
            if not os.path.isdir(subject_path):
                continue
                
            subject_indices = []
            
            for video in os.listdir(subject_path):
                video_path = os.path.join(subject_path, video)
                if not os.path.isdir(video_path):
                    continue
                    
                # Determine label based on video name
                label = 0 if "BL1" in video else 1
                
                # Get all frames in order
                frames = sorted([f for f in os.listdir(video_path) if f.endswith(('.jpg', '.png'))])
                
                for frame in frames:
                    frame_path = os.path.join(video_path, frame)
                    self.samples.append((frame_path, label))
                    subject_indices.append(len(self.samples) - 1)
            
            self.subject_to_indices[subject] = subject_indices

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label 