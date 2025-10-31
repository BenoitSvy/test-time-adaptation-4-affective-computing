import os
import sys
import json

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import logging
import time
from datetime import datetime
import psutil
import GPUtil
from dataset import BiovidDataset, get_dataloaders
from model import PainRecognitionModel
from sklearn.metrics import accuracy_score, f1_score

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def log_gpu_memory(logger):
    if torch.cuda.is_available():
        gpu = GPUtil.getGPUs()[0]
        logger.info(f"GPU Memory: {gpu.memoryUsed}MB / {gpu.memoryTotal}MB")
        logger.info(f"GPU Utilization: {gpu.load*100}%")

def log_system_info(logger):
    logger.info(f"CPU Usage: {psutil.cpu_percent()}%")
    logger.info(f"RAM Usage: {psutil.virtual_memory().percent}%")
    log_gpu_memory(logger)

def train_epoch(model, train_loader, criterion, optimizer, device, logger):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    batch_times = []
    
    # Enable automatic mixed precision
    scaler = torch.amp.GradScaler('cuda')
    
    pbar = tqdm(train_loader, desc='Training')
    for batch_idx, batch in enumerate(pbar):
        batch_start = time.time()
        
        images = batch['image'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # Use automatic mixed precision
        with torch.amp.autocast('cuda'):
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        # Scale loss and backpropagate
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        batch_time = time.time() - batch_start
        batch_times.append(batch_time)
        
        pbar.set_postfix({
            'loss': total_loss / (pbar.n + 1),
            'acc': 100. * correct / total,
            'time': f"{np.mean(batch_times[-10:]):.3f}s"
        })
    
    return total_loss / len(train_loader), 100. * correct / total

def validate(model, val_loader, criterion, device, logger):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader, desc='Validation')):
            images = batch['image'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)
            
            # Use automatic mixed precision
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate additional metrics
    accuracy = accuracy_score(all_labels, all_preds) * 100  # Convert to percentage
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return {
        'loss': total_loss / len(val_loader),
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1
    }

def plot_metrics(train_losses, train_accs, val_losses, val_accs, save_path):
    plt.figure(figsize=(16, 8))
    
    # Plot losses
    plt.subplot(2, 2, 1)
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.grid(True, alpha=0.3)
    
    # Plot accuracies
    plt.subplot(2, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Train Acc', linewidth=2)
    plt.plot(epochs, val_accs, 'r-', label='Val Acc', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Training and Validation Accuracy')
    plt.grid(True, alpha=0.3)
    
    # Plot accuracy gap (overfitting indicator)
    plt.subplot(2, 2, 3)
    acc_gap = [train - val for train, val in zip(train_accs, val_accs)]
    plt.plot(epochs, acc_gap, 'g-', linewidth=2)
    plt.axhline(y=5, color='orange', linestyle='--', alpha=0.7, label='Warning threshold (5%)')
    plt.axhline(y=10, color='red', linestyle='--', alpha=0.7, label='Overfitting threshold (10%)')
    plt.xlabel('Epoch')
    plt.ylabel('Train-Val Accuracy Gap (%)')
    plt.title('Overfitting Indicator (Train-Val Gap)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot loss trends (derivatives)
    plt.subplot(2, 2, 4)
    if len(train_losses) >= 2:
        train_loss_trends = [train_losses[i] - train_losses[i-1] for i in range(1, len(train_losses))]
        val_loss_trends = [val_losses[i] - val_losses[i-1] for i in range(1, len(val_losses))]
        trend_epochs = range(2, len(train_losses) + 1)
        
        plt.plot(trend_epochs, train_loss_trends, 'b-', label='Train Loss Trend', linewidth=2)
        plt.plot(trend_epochs, val_loss_trends, 'r-', label='Val Loss Trend', linewidth=2)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        plt.xlabel('Epoch')
        plt.ylabel('Loss Change')
        plt.title('Loss Trends (Epoch-to-Epoch Change)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Highlight potential overfitting periods
        for i, (train_trend, val_trend) in enumerate(zip(train_loss_trends, val_loss_trends)):
            if train_trend < -0.01 and val_trend > 0.01:  # Train decreasing, val increasing
                plt.axvline(x=i+2, color='red', alpha=0.3, linestyle=':', linewidth=3)
    
    plt.suptitle('Training Progress and Overfitting Analysis', fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create additional overfitting summary plot
    summary_path = save_path.replace('.png', '_overfitting_summary.png')
    plt.figure(figsize=(12, 8))
    
    # Main metrics plot
    plt.subplot(2, 1, 1)
    plt.plot(epochs, train_accs, 'b-', label='Train Accuracy', linewidth=3, alpha=0.8)
    plt.plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=3, alpha=0.8)
    
    # Find best validation accuracy
    best_val_idx = np.argmax(val_accs)
    plt.axvline(x=best_val_idx+1, color='green', linestyle='--', alpha=0.7, 
                label=f'Best Val Acc: {val_accs[best_val_idx]:.2f}% (Epoch {best_val_idx+1})')
    
    # Highlight overfitting region
    if len(val_accs) > best_val_idx + 3:
        plt.axvspan(best_val_idx+1, len(epochs), alpha=0.2, color='red', 
                   label='Potential Overfitting Region')
    
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Overfitting Detection: Train vs Validation Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Accuracy gap analysis
    plt.subplot(2, 1, 2)
    plt.plot(epochs, acc_gap, 'purple', linewidth=3, alpha=0.8)
    plt.fill_between(epochs, acc_gap, alpha=0.3, color='purple')
    plt.axhline(y=5, color='orange', linestyle='--', alpha=0.7, linewidth=2, 
                label='Caution: 5% gap')
    plt.axhline(y=10, color='red', linestyle='--', alpha=0.7, linewidth=2, 
                label='Overfitting: 10% gap')
    
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy Gap (%)')
    plt.title('Train-Validation Accuracy Gap (Overfitting Severity)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    # Load configuration
    config = load_config('source/cfg.yaml')
    
    # Setup logging
    logger = setup_logging(config['output']['save_dir'])
    logger.info("Starting training with configuration:")
    logger.info(yaml.dump(config))
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        # Enable cuDNN benchmarking and deterministic mode
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    
    # Create model
    model = PainRecognitionModel(
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained'],
        normalization_type=config['model']['normalization_type']
    ).to(device)
    
    # Log the normalization type being used
    logger.info(f"Using normalization type: {model.normalization_type}")
    
    # Create dataloaders with subject-based split
    train_loader, val_loader = get_dataloaders(
        config['data']['source_dir'],
        config['data']['batch_size'],
        config['data']['num_workers']
    )
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    
    # Log train/val subjects
    train_subjects = list(set(s['subject'] for s in train_loader.dataset.samples))
    val_subjects = list(set(s['subject'] for s in val_loader.dataset.samples))
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['optimizer']['lr'],
        weight_decay=config['training']['optimizer']['weight_decay']
    )
    scheduler = StepLR(
        optimizer,
        step_size=config['training']['scheduler']['step_size'],
        gamma=config['training']['scheduler']['gamma']
    )
    
    # Early stopping parameters
    early_stopping_patience = config['training'].get('early_stopping_patience', 10)
    early_stopping_min_delta = config['training'].get('early_stopping_min_delta', 0.001)
    epochs_without_improvement = 0
    
    # Training loop
    best_val_acc = 0
    best_epoch = 0
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    
    for epoch in range(config['training']['epochs']):
        epoch_start = time.time()
        logger.info(f'\nEpoch {epoch+1}/{config["training"]["epochs"]}')
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, logger)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, logger)
        val_losses.append(val_metrics['loss'])
        val_accs.append(val_metrics['accuracy'])
        
        # Update learning rate
        scheduler.step()
        
        # Check for improvement
        improvement = val_metrics['accuracy'] - best_val_acc
        
        # Save best model with normalization type in filename
        if improvement > early_stopping_min_delta:
            best_val_acc = val_metrics['accuracy']
            best_epoch = epoch
            epochs_without_improvement = 0
            
            # Create filename with normalization type
            norm_type = model.normalization_type
            model_filename = f'best_model_{norm_type}.pth'
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_acc': best_val_acc,
                'train_subjects': train_subjects,
                'val_subjects': val_subjects,
                'normalization_type': norm_type
            }, os.path.join(config['output']['save_dir'], model_filename))
            logger.info(f'New best model saved with validation accuracy: {best_val_acc:.2f}% (improvement: +{improvement:.3f}%)')
            logger.info(f'Model saved as: {model_filename}')
        else:
            epochs_without_improvement += 1
            logger.info(f'No improvement in validation accuracy (best: {best_val_acc:.2f}% at epoch {best_epoch+1})')
        
        # Check overfitting indicators
        train_val_gap = train_acc - val_metrics['accuracy']
        if len(train_losses) >= 2:
            train_loss_trend = train_losses[-1] - train_losses[-2]
            val_loss_trend = val_losses[-1] - val_losses[-2]
            
            if train_loss_trend < 0 and val_loss_trend > 0 and train_val_gap > 5:
                logger.warning(f"⚠️  Potential overfitting detected:")
                logger.warning(f"   Train-Val accuracy gap: {train_val_gap:.2f}%")
                logger.warning(f"   Train loss decreasing: {train_loss_trend:.4f}")
                logger.warning(f"   Val loss increasing: {val_loss_trend:.4f}")
        
        # Early stopping check
        if epochs_without_improvement >= early_stopping_patience:
            logger.info(f"Early stopping triggered after {early_stopping_patience} epochs without improvement")
            logger.info(f"Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch+1}")
            break
        
        epoch_time = time.time() - epoch_start
        logger.info(f'Epoch {epoch+1} completed in {epoch_time:.2f}s')
        logger.info(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        logger.info(f'Val Loss: {val_metrics["loss"]:.4f}, Val Acc: {val_metrics["accuracy"]:.2f}%')
        logger.info(f'Val Macro F1: {val_metrics["macro_f1"]:.4f}')
        logger.info(f'Val Weighted F1: {val_metrics["weighted_f1"]:.4f}')
        logger.info(f'Learning rate: {scheduler.get_last_lr()[0]:.6f}')
        logger.info(f'Epochs without improvement: {epochs_without_improvement}/{early_stopping_patience}')
        log_system_info(logger)
    
    # Plot and save metrics
    os.makedirs(config['output']['save_dir'], exist_ok=True)
    plot_metrics(
        train_losses, train_accs,
        val_losses, val_accs,
        os.path.join(config['output']['save_dir'], 'training_metrics.png')
    )
    
    # Save final results
    results = {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'val_losses': val_losses,
        'val_accs': val_accs,
        'best_val_acc': best_val_acc,
        'train_subjects': train_subjects,
        'val_subjects': val_subjects,
        'normalization_type': model.normalization_type
    }
    
    with open(os.path.join(config['output']['save_dir'], 'training_results.json'), 'w') as f:
        json.dump(results, f, indent=4)
    
    logger.info("Training completed!")

if __name__ == '__main__':
    main() 