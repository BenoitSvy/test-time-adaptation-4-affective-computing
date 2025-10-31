"""
Utility functions for logging, batch creation, and system monitoring.
"""

import os
import torch
import random
import logging
from datetime import datetime
import psutil
import GPUtil


def setup_logging(base_dir: str):
    """
    Setup logging configuration and create run directory.
    
    Args:
        base_dir: Base directory for saving logs and results
        
    Returns:
        Tuple of (logger, run_dir)
    """
    # Create timestamp for the run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create new directory for this run
    run_dir = os.path.join(base_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    
    # Setup logging
    log_file = os.path.join(run_dir, f'tta.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Created new run directory: {run_dir}")
    return logger, run_dir


def log_gpu_memory(logger):
    """Log current GPU memory usage"""
    if torch.cuda.is_available():
        gpu = GPUtil.getGPUs()[0]
        logger.info(f"GPU Memory: {gpu.memoryUsed}MB / {gpu.memoryTotal}MB")
        logger.info(f"GPU Utilization: {gpu.load*100}%")


def log_system_info(logger):
    """Log system resource usage (CPU, RAM, GPU)"""
    logger.info(f"CPU Usage: {psutil.cpu_percent()}%")
    logger.info(f"RAM Usage: {psutil.virtual_memory().percent}%")
    log_gpu_memory(logger)


def create_batches_with_memory_management(frames, batch_size, device, dataset, subject, video_name='mixed_frames'):
    """
    Create batches with automatic memory management and batch size reduction on OOM.
    
    Args:
        frames: List of frame samples to batch
        batch_size: Initial batch size to try
        device: Device to load batches on
        dataset: Dataset object to load frames from
        subject: Subject identifier
        video_name: Video identifier
        
    Returns:
        Tuple of (batches, actual_batch_size)
    """
    original_batch_size = batch_size
    current_batch_size = batch_size
    
    while current_batch_size > 1:
        try:
            batches = []
            for i in range(0, len(frames), current_batch_size):
                batch_frames = frames[i:i + current_batch_size]
                if len(batch_frames) < current_batch_size:
                    continue  # Skip incomplete batches
                
                # Load images for this batch
                batch_images = []
                batch_labels = []
                for frame in batch_frames:
                    idx = dataset.samples.index(frame)
                    sample = dataset[idx]
                    batch_images.append(sample['image'])
                    batch_labels.append(sample['label'])
                
                # Stack and move to GPU immediately
                batch = {
                    'image': torch.stack(batch_images).to(device, non_blocking=True),
                    'label': torch.stack(batch_labels).to(device, non_blocking=True),
                    'subject': subject,
                    'video': video_name
                }
                batches.append(batch)
                
                # Clear memory after creating each batch
                torch.cuda.empty_cache()
            
            # If we get here, batch creation was successful
            if current_batch_size != original_batch_size:
                print(f"Warning: Reduced batch size from {original_batch_size} to {current_batch_size} due to memory constraints")
            return batches, current_batch_size
            
        except torch.cuda.OutOfMemoryError:
            # Reduce batch size and try again
            current_batch_size = max(1, current_batch_size // 2)
            torch.cuda.empty_cache()
            print(f"Memory error, reducing batch size to {current_batch_size}")
            
            if current_batch_size == 1:
                raise RuntimeError("Cannot create batches even with batch size 1. Insufficient GPU memory.")
    
    raise RuntimeError("Failed to create batches due to memory constraints")

