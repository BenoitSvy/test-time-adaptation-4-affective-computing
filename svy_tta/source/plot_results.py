import os
import json
import matplotlib.pyplot as plt
import numpy as np

def plot_training_results(json_path, save_dir=None):
    """
    Plot training results from a JSON file containing training metrics.
    
    Args:
        json_path (str): Path to the JSON file containing training results
        save_dir (str, optional): Directory to save the plots. If None, uses the same directory as the JSON file.
    """
    # Load results
    with open(json_path, 'r') as f:
        results = json.load(f)
    
    # Extract metrics
    train_losses = results['train_losses']
    train_accs = results['train_accs']
    val_losses = results['val_losses']
    val_accs = results['val_accs']
    best_val_acc = results['best_val_acc']
    
    # Create save directory if needed
    if save_dir is None:
        save_dir = os.path.dirname(json_path)
    os.makedirs(save_dir, exist_ok=True)
    
    # Create main metrics plot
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
    
    plt.suptitle('Training Progress and Overfitting Analysis', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create overfitting summary plot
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
    plt.savefig(os.path.join(save_dir, 'overfitting_summary.png'), dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    # Use fixed path to the JSON file in source/outputs
    json_path = os.path.join('source', 'outputs', 'training_results.json')
    plot_training_results(json_path) 