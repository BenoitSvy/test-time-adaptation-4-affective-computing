"""
Visualization functions for TTA results, including UMAP projections and comparisons.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import umap


def plot_predictions_comparison(batch_features: np.ndarray, batch_predictions: np.ndarray,
                                final_features: np.ndarray, final_predictions: np.ndarray,
                                batch_true_labels: np.ndarray, final_true_labels: np.ndarray,
                                save_dir: str, title_prefix: str, method_name: str):
    """
    Create two UMAP plots comparing predictions:
    1. Batch-by-batch predictions (progressive adaptation)
    2. Final adaptation predictions (model adapted on all data)
    Shows accuracy in titles
    
    Args:
        batch_features: Features from batch-by-batch adaptation
        batch_predictions: Predictions from batch-by-batch adaptation
        final_features: Features from final adaptation
        final_predictions: Predictions from final adaptation
        batch_true_labels: Ground truth labels for batch-by-batch
        final_true_labels: Ground truth labels for final adaptation
        save_dir: Directory to save the plot
        title_prefix: Prefix for plot title
        method_name: Name of the TTA method
        
    Returns:
        Path to saved plot
    """
    # Create UMAP projections
    reducer = umap.UMAP(random_state=42)
    
    # Project batch-by-batch features
    batch_embeddings = reducer.fit_transform(batch_features)
    
    # Project final features using same reducer for consistency
    final_embeddings = reducer.transform(final_features)
    
    # Calculate accuracies for titles
    batch_accuracy = np.mean(batch_predictions == batch_true_labels)
    final_accuracy = np.mean(final_predictions == final_true_labels)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Colors for predictions: Blue=No Pain (0), Red=Pain (1)
    colors = ['blue', 'red']
    prediction_labels = ['No Pain (BL1)', 'Pain (PA4)']
    
    # Plot 1: Batch-by-batch predictions
    for pred_class in [0, 1]:
        mask = batch_predictions == pred_class
        if np.any(mask):
            ax1.scatter(batch_embeddings[mask, 0], batch_embeddings[mask, 1], 
                       c=colors[pred_class], alpha=0.6, s=30, 
                       label=f'Predicted {prediction_labels[pred_class]}')
    
    ax1.set_title(f'{title_prefix} - Batch-by-Batch Predictions\n({method_name} Method) - Accuracy: {batch_accuracy:.1%}')
    ax1.set_xlabel('UMAP 1')
    ax1.set_ylabel('UMAP 2')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final adaptation predictions
    for pred_class in [0, 1]:
        mask = final_predictions == pred_class
        if np.any(mask):
            ax2.scatter(final_embeddings[mask, 0], final_embeddings[mask, 1], 
                       c=colors[pred_class], alpha=0.6, s=30, 
                       label=f'Predicted {prediction_labels[pred_class]}')
    
    ax2.set_title(f'{title_prefix} - Final Adaptation Predictions\n({method_name} Method) - Accuracy: {final_accuracy:.1%}')
    ax2.set_xlabel('UMAP 1')
    ax2.set_ylabel('UMAP 2')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Add statistics about prediction distributions and accuracy
    batch_pain_ratio = np.mean(batch_predictions == 1)
    final_pain_ratio = np.mean(final_predictions == 1)
    pain_pred_change = final_pain_ratio - batch_pain_ratio
    accuracy_change = final_accuracy - batch_accuracy
    
    # Add text with prediction statistics
    stats_text = f"Batch-by-batch: {batch_pain_ratio:.1%} Pain predictions, {batch_accuracy:.1%} Accuracy | "
    stats_text += f"Final adaptation: {final_pain_ratio:.1%} Pain predictions, {final_accuracy:.1%} Accuracy | "
    stats_text += f"Accuracy Change: {accuracy_change:+.1%}"
    
    plt.figtext(0.5, 0.02, stats_text, ha='center', fontsize=12, 
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    
    # Save the plot
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'predictions_comparison.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    return save_path

