"""
Metrics computation and aggregation functions for TTA evaluation.
"""

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from collections import defaultdict
from typing import Dict


def compute_metrics(outputs: torch.Tensor, labels: torch.Tensor) -> Dict:
    """
    Compute classification metrics from model outputs and labels.
    
    Args:
        outputs: Model logits [batch_size, num_classes]
        labels: Ground truth labels [batch_size]
        
    Returns:
        Dictionary containing accuracy, F1 scores, entropy, and confusion matrix
    """
    # Move labels to the same device as outputs
    labels = labels.to(outputs.device)
    
    probs = F.softmax(outputs, dim=1)
    preds = outputs.argmax(1)
    
    # Classification accuracy
    acc = (preds == labels).float().mean().item()
    
    # F1 scores
    f1_weighted = f1_score(labels.cpu(), preds.cpu(), average='weighted')
    f1_macro = f1_score(labels.cpu(), preds.cpu(), average='macro')
    
    # Entropy
    entropy = -(probs * torch.log(probs + 1e-6)).sum(1).mean().item()
    
    # Confusion matrix - force 2x2 matrix for binary classification
    cm = confusion_matrix(labels.cpu(), preds.cpu(), labels=[0, 1])
    
    return {
        'accuracy': acc,
        'f1_weighted': f1_weighted,
        'f1_macro': f1_macro,
        'entropy': entropy,
        'confusion_matrix': cm.tolist()
    }


def calculate_subject_averages(metrics):
    """
    Calculate average metrics for each subject across all videos and batches.
    
    Args:
        metrics: Nested dict structure {subject: {video: [batch_metrics]}}
        
    Returns:
        Dictionary with averaged metrics per subject
    """
    subject_metrics = defaultdict(lambda: defaultdict(list))
    
    # Iterate through all subjects
    for subject, videos in metrics.items():
        # Iterate through all videos of the subject
        for video, batch_metrics in videos.items():
            # Iterate through all batches of the video
            for batch_metric in batch_metrics:
                # For each metric
                for metric_name, value in batch_metric.items():
                    if metric_name != 'confusion_matrix':  # Ignore confusion matrix
                        subject_metrics[subject][metric_name].append(value)
    
    # Calculate averages
    averages = {}
    for subject in subject_metrics:
        averages[subject] = {
            metric: np.mean(values) 
            for metric, values in subject_metrics[subject].items()
        }
    
    return averages

