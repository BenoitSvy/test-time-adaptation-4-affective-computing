"""
Main script for running Test-Time Adaptation (TTA) experiments.
"""

import os
import sys
import yaml
import torch
import json
import time
from tqdm import tqdm

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from source.model import PainRecognitionModel
from source.dataset import BiovidDataset

# Import TTA modules
from adapters import (
    get_model_path,
    SourceOnlyAdapter,
    BatchNormAdapter,
    TentAdapter,
    OracleAdapter,
    CottaAdapter,
    ViTTAAdapter
)
from metrics import compute_metrics, calculate_subject_averages
from utils import setup_logging, log_system_info, create_batches_with_memory_management
from visualization import plot_predictions_comparison


def validate_configuration(config):
    """Validate configuration for logical consistency"""
    frame_sampling = config['data'].get('frame_sampling', 'consecutive')
    reset_on = config['adaptation'].get('reset_on', 'subject')
    
    if frame_sampling == 'mixed' and reset_on == 'video':
        raise ValueError(
            "Configuration error: frame_sampling='mixed' is incompatible with reset_on='video'. "
            "In mixed mode, frames from all videos are shuffled together, so the concept of 'video' "
            "no longer exists. Please use reset_on='subject' or reset_on='never' with mixed sampling."
        )


def setup_device_and_optimization(logger):
    """Setup device and CUDA optimizations"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.empty_cache()
        # Reduce memory fraction to leave more room for processing
        torch.cuda.set_per_process_memory_fraction(0.7)
        # Set memory allocation configuration to reduce fragmentation
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    return device


def load_model(config, device, logger):
    """Load the source model from checkpoint"""
    # Determine normalization type from config
    normalization_type = config['model'].get('normalization_type', 'batchnorm')
    logger.info(f"Using normalization type: {normalization_type}")
    
    # Build model path automatically
    model_path = get_model_path(config)
    
    # Check if model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Load the checkpoint
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Verify normalization type from checkpoint if available
    if 'normalization_type' in checkpoint:
        checkpoint_norm_type = checkpoint['normalization_type']
        if checkpoint_norm_type != normalization_type:
            logger.warning(f"Normalization type mismatch: config={normalization_type}, checkpoint={checkpoint_norm_type}")
            logger.warning(f"Using normalization type from config: {normalization_type}")
    
    # Create model with the correct normalization type
    model = PainRecognitionModel(
        num_classes=config['model']['num_classes'],
        normalization_type=normalization_type
    ).to(device)
    
    # Load the model state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"Loaded source model successfully with {normalization_type} normalization")
    
    return model


def create_adapter(method, model, config, device, logger):
    """Create the appropriate TTA adapter based on method name"""
    if method == 'source_only':
        adapter = SourceOnlyAdapter(model, config, logger)
    elif method == 'batch_norm':
        adapter = BatchNormAdapter(model, config, logger)
    elif method == 'tent':
        adapter = TentAdapter(model, config, logger)
    elif method == 'cotta':
        adapter = CottaAdapter(model, config, logger)
    elif method == 'vitta':
        adapter = ViTTAAdapter(model, config, logger)
    elif method == 'oracle':
        adapter = OracleAdapter(model, config, device, logger)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    logger.info(f"Created {method} adapter")
    return adapter


def select_subjects_and_videos(dataset, config, logger):
    """Select subjects and videos based on configuration"""
    # Extract unique subjects from samples
    all_subjects = sorted(set(sample['subject'] for sample in dataset.samples))
    logger.info(f"Found {len(all_subjects)} unique subjects")
    
    # Select specified subjects
    if 'subject_indices' in config['data']:
        subject_indices = config['data']['subject_indices']
        if isinstance(subject_indices, list):
            # Convert indices to subjects (indices start at 1)
            subjects = [all_subjects[i-1] for i in subject_indices if 1 <= i <= len(all_subjects)]
            logger.info(f"Selected subjects with indices {subject_indices}: {subjects}")
        else:
            logger.warning("subject_indices must be a list, using all subjects")
            subjects = all_subjects
    else:
        subjects = all_subjects
    
    return subjects, all_subjects


def process_mixed_sampling(subject, subject_videos, dataset, config, adapter, model, device, logger):
    """Process frames with mixed (shuffled) sampling strategy"""
    logger.info(f"\nProcessing mixed sampling for subject {subject}")
    
    # Get frames from selected videos only
    all_selected_frames = []
    for video in subject_videos:
        video_frames = [f for f in dataset.samples if f['video'] == video]
        all_selected_frames.extend(video_frames)
    
    # Set random seed if specified for reproducible shuffling
    if 'random_seed' in config['data']:
        import random
        random.seed(config['data']['random_seed'])
        
    import random
    random.shuffle(all_selected_frames)  # Random shuffle
    logger.info(f"Mixed sampling: using {len(all_selected_frames)} frames from {len(subject_videos)} selected videos of subject {subject}")
    
    # Create batches from mixed frames
    batches, current_batch_size = create_batches_with_memory_management(
        all_selected_frames, config['adaptation']['batch_size'], device, dataset, subject
    )
    
    logger.info(f"Created {len(batches)} mixed batches for subject {subject}")
    
    # Process batches
    batch_metrics, all_batch_features, all_batch_predictions, all_batch_true_labels = process_batches(
        batches, adapter, model, logger, subject=subject, video_name='mixed_frames'
    )
    
    # Create subject metrics structure
    subject_metrics = {'mixed_frames': batch_metrics}
    
    # Convert to numpy arrays
    if all_batch_features:
        batch_features = torch.cat(all_batch_features, dim=0).numpy()
        batch_predictions = torch.cat(all_batch_predictions, dim=0).numpy()
        batch_true_labels = torch.cat(all_batch_true_labels, dim=0).numpy()
    else:
        batch_features = batch_predictions = batch_true_labels = None
    
    return subject_metrics, batches, batch_features, batch_predictions, batch_true_labels


def process_consecutive_sampling(subject, subject_videos, dataset, config, adapter, model, device, logger, reset_on):
    """Process frames with consecutive (per-video) sampling strategy"""
    subject_metrics = {}
    all_consecutive_features = []
    all_consecutive_predictions = []
    all_consecutive_true_labels = []
    subject_all_batches = []
    
    for video in tqdm(subject_videos, desc=f'Processing videos for {subject}'):
        logger.info(f"\nProcessing video: {video}")
        video_start = time.time()
        
        # Get frames for this video
        video_frames = [f for f in dataset.samples if f['video'] == video]
        video_frames.sort(key=lambda x: x['path'])
        logger.info(f"Found {len(video_frames)} frames in video {video}")
        
        # Create batches for this video
        batches, current_batch_size = create_batches_with_memory_management(
            video_frames, config['adaptation']['batch_size'], device, dataset, subject, video
        )
        
        # Process batches for this video
        batch_metrics, video_batch_features, video_batch_predictions, video_batch_true_labels = process_batches(
            batches, adapter, model, logger, subject=subject, video_name=video
        )
        
        # Store video metrics
        subject_metrics[video] = batch_metrics
        
        # Accumulate video data
        if video_batch_features:
            all_consecutive_features.extend(video_batch_features)
            all_consecutive_predictions.extend(video_batch_predictions)
            all_consecutive_true_labels.extend(video_batch_true_labels)
        
        # Store batches for subject-level final adaptation
        if reset_on == 'subject':
            cpu_batches = [{
                'image': b['image'].detach().cpu(),
                'label': b['label'].detach().cpu(),
                'subject': b['subject'],
                'video': b['video']
            } for b in batches]
            subject_all_batches.extend(cpu_batches)
            torch.cuda.empty_cache()
        
        video_time = time.time() - video_start
        logger.info(f"Video {video} completed in {video_time:.2f}s")
        
        # Handle video-level final adaptation and reset
        if reset_on == 'video':
            subject_final_metrics = handle_video_level_final_adaptation(
                video, batches, adapter, config, logger
            )
            if subject_final_metrics:
                return subject_metrics, subject_all_batches, all_consecutive_features, all_consecutive_predictions, all_consecutive_true_labels, subject_final_metrics
    
    # Concatenate all consecutive data
    if all_consecutive_features:
        batch_features = torch.cat(all_consecutive_features, dim=0).numpy()
        batch_predictions = torch.cat(all_consecutive_predictions, dim=0).numpy()
        batch_true_labels = torch.cat(all_consecutive_true_labels, dim=0).numpy()
    else:
        batch_features = batch_predictions = batch_true_labels = None
    
    return subject_metrics, subject_all_batches, batch_features, batch_predictions, batch_true_labels, {}


def process_batches(batches, adapter, model, logger, subject=None, video_name=None):
    """Process batches with the adapter and collect metrics"""
    batch_metrics = []
    all_batch_features = []
    all_batch_predictions = []
    all_batch_true_labels = []
    
    # Check if this is ViTTA adapter for video-level adaptation
    if isinstance(adapter, ViTTAAdapter):
        logger.info(f"\n=== ViTTA Video-Level Adaptation for {video_name} ===")
        
        try:
            # Perform video-level adaptation with loss plotting
            all_outputs = adapter.adapt_video(batches, subject=subject, video_name=video_name)
            
            # Process outputs for each batch
            for i, (batch, outputs) in enumerate(zip(batches, all_outputs)):
                predictions = outputs.argmax(1)
                
                # Compute metrics
                metrics = compute_metrics(outputs, batch['label'])
                batch_metrics.append(metrics)
                
                # Store features and predictions for visualization
                features = model.get_features(batch['image'])
                all_batch_features.append(features.detach().cpu())
                all_batch_predictions.append(predictions.detach().cpu())
                all_batch_true_labels.append(batch['label'].detach().cpu())
                
                logger.info(f"ViTTA batch {i+1} metrics - Accuracy: {metrics['accuracy']:.3f}, F1: {metrics['f1_weighted']:.3f}, Entropy: {metrics['entropy']:.3f}")
            
        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"CUDA out of memory error in ViTTA adaptation: {e}")
            logger.error("Try reducing batch size or using a smaller model")
            raise
        finally:
            torch.cuda.empty_cache()
            log_system_info(logger)
    else:
        # Other adapters: Process batches individually
        for i, batch in enumerate(batches):
            batch_start = time.time()
            logger.info(f"\nProcessing batch {i+1}/{len(batches)}")
            
            try:
                # Adapt model and get predictions
                outputs = adapter.adapt(batch)
                predictions = outputs.argmax(1)
                
                # Compute metrics
                metrics = compute_metrics(outputs, batch['label'])
                batch_metrics.append(metrics)
                
                # Store features and predictions for visualization
                features = model.get_features(batch['image'])
                all_batch_features.append(features.detach().cpu())
                all_batch_predictions.append(predictions.detach().cpu())
                all_batch_true_labels.append(batch['label'].detach().cpu())
                
                batch_time = time.time() - batch_start
                logger.info(f"Batch {i+1} completed in {batch_time:.2f}s")
                logger.info(f"Batch metrics - Accuracy: {metrics['accuracy']:.3f}, F1: {metrics['f1_weighted']:.3f}, Entropy: {metrics['entropy']:.3f}")
                
            except torch.cuda.OutOfMemoryError as e:
                logger.error(f"CUDA out of memory error in batch {i+1}: {e}")
                logger.error("Try reducing batch size or using a smaller model")
                raise
            finally:
                torch.cuda.empty_cache()
                log_system_info(logger)
    
    return batch_metrics, all_batch_features, all_batch_predictions, all_batch_true_labels


def handle_video_level_final_adaptation(video, batches, adapter, config, logger):
    """Handle final adaptation for video-level reset"""
    subject_final_metrics = {}
    
    if config['adaptation'].get('enable_final_adaptation', True):
        logger.info(f"\n=== Performing final adaptation for video {video} ===")
        
        # Reset model to source state before final adaptation
        adapter.reset()
        
        # Perform final adaptation on all batches of this video
        final_outputs = adapter.final_adapt(batches)
        
        # Compute final metrics for each batch
        final_batch_metrics = []
        for batch_idx, (batch, outputs) in enumerate(zip(batches, final_outputs)):
            final_metrics = compute_metrics(outputs, batch['label'])
            final_batch_metrics.append(final_metrics)
            logger.info(f"Final metrics for batch {batch_idx+1}: {final_metrics}")
        
        # Store final metrics
        subject_final_metrics[video] = final_batch_metrics
        logger.info(f"Final adaptation for video {video} completed")
    elif not config['adaptation'].get('enable_final_adaptation', True):
        # Reset without final adaptation
        adapter.reset()
    
    return subject_final_metrics


def handle_subject_level_final_adaptation(subject, subject_all_batches, adapter, device, model, config, logger, 
                                         subject_videos, frame_sampling, batch_features_array, batch_predictions_array, 
                                         batch_true_labels_array, config_path, run_dir):
    """Handle final adaptation for subject-level reset"""
    subject_final_metrics = {}
    
    if not config['adaptation'].get('enable_final_adaptation', True):
        return subject_final_metrics
    
    logger.info(f"\n=== Performing final adaptation for subject {subject} ===")
    
    # Reset model to source state before final adaptation
    adapter.reset()
    
    # Perform final adaptation on all batches of this subject
    final_outputs = adapter.final_adapt(subject_all_batches)
    
    # Compute final metrics for each batch
    final_batch_metrics = []
    all_final_predictions = []
    all_final_features = []
    all_final_true_labels = []
    
    for batch_idx, (batch, outputs) in enumerate(zip(subject_all_batches, final_outputs)):
        final_metrics = compute_metrics(outputs, batch['label'].to(device))
        final_batch_metrics.append(final_metrics)
        
        # Collect final predictions and features
        final_predictions = outputs.argmax(1)
        all_final_predictions.append(final_predictions.cpu())
        all_final_true_labels.append(batch['label'].cpu())
        
        # Get features from final adapted model
        model.eval()
        with torch.no_grad():
            features = model.get_features(batch['image'].to(device))
            all_final_features.append(features.cpu())
        
        # Clear GPU cache after processing each batch
        torch.cuda.empty_cache()
        
        if batch_idx < 5:  # Log first few batches
            logger.info(f"Final metrics for batch {batch_idx+1}: {final_metrics}")
    
    # Organize final metrics by video
    if frame_sampling == 'mixed':
        subject_final_metrics['mixed_frames'] = final_batch_metrics
    else:
        # Group final metrics by video
        batch_idx = 0
        for video in subject_videos:
            video_batches_count = len([b for b in subject_all_batches if b['video'] == video])
            if video_batches_count > 0:
                subject_final_metrics[video] = final_batch_metrics[batch_idx:batch_idx + video_batches_count]
                batch_idx += video_batches_count
    
    # Create prediction comparison plots
    if config['output'].get('save_projections', True) and all_final_features:
        create_comparison_plots(
            all_final_features, all_final_predictions, all_final_true_labels,
            batch_features_array, batch_predictions_array, batch_true_labels_array,
            subject, frame_sampling, config_path, run_dir, logger
        )
    
    logger.info(f"Final adaptation for subject {subject} completed")
    return subject_final_metrics


def create_comparison_plots(all_final_features, all_final_predictions, all_final_true_labels,
                            batch_features_array, batch_predictions_array, batch_true_labels_array,
                            subject, frame_sampling, config_path, run_dir, logger):
    """Create prediction comparison plots"""
    # Concatenate final adaptation data
    final_features_array = torch.cat(all_final_features, dim=0).numpy()
    final_predictions_array = torch.cat(all_final_predictions, dim=0).numpy()
    final_true_labels_array = torch.cat(all_final_true_labels, dim=0).numpy()
    
    # Set title prefix based on sampling mode
    if frame_sampling == 'mixed':
        title_prefix = f"Subject {subject} - Mixed Sampling"
    else:
        title_prefix = f"Subject {subject} - Consecutive Sampling"
    
    # Determine method name from config file
    method_name = os.path.basename(config_path).split('.')[0].upper()
    
    # Create comparison plot
    plot_dir = os.path.join(run_dir, 'prediction_comparisons', subject)
    plot_path = plot_predictions_comparison(
        batch_features_array, batch_predictions_array,
        final_features_array, final_predictions_array,
        batch_true_labels_array, final_true_labels_array,
        plot_dir, title_prefix, method_name
    )
    logger.info(f"Saved prediction comparison plot to {plot_path}")


def save_metrics(all_metrics, all_final_metrics, run_dir, config, logger):
    """Save all metrics to files"""
    # Save batch-by-batch metrics
    metrics_path = os.path.join(run_dir, config['output']['metrics_file'])
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    logger.info(f"Saved batch-by-batch metrics to {metrics_path}")
    
    # Save final adaptation metrics if any were computed
    if any(subject_final_metrics for subject_final_metrics in all_final_metrics.values()):
        final_metrics_path = os.path.join(run_dir, 'final_metrics.json')
        with open(final_metrics_path, 'w') as f:
            json.dump(all_final_metrics, f, indent=2)
        logger.info(f"Saved final adaptation metrics to {final_metrics_path}")
        
        # Calculate and save final adaptation averages
        final_averages = calculate_subject_averages(all_final_metrics)
        final_averages_path = os.path.join(run_dir, 'final_metrics_averages.json')
        with open(final_averages_path, 'w') as f:
            json.dump(final_averages, f, indent=4)
        logger.info(f"Saved final adaptation averages to {final_averages_path}")
    
    # Calculate and save batch-by-batch averages
    averages = calculate_subject_averages(all_metrics)
    averages_path = os.path.join(run_dir, 'metrics_averages.json')
    with open(averages_path, 'w') as f:
        json.dump(averages, f, indent=4)
    logger.info(f"Saved batch-by-batch averages to {averages_path}")


def run_tta(config_path: str):
    """Main function to run Test-Time Adaptation experiments"""
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Validate configuration
    validate_configuration(config)
    
    # Setup logging and get run directory
    base_dir = config['output']['base_dir']
    logger, run_dir = setup_logging(base_dir)
    logger.info("Starting test time adaptation with configuration:")
    logger.info(yaml.dump(config))
    
    # Log configuration
    frame_sampling = config['data'].get('frame_sampling', 'consecutive')
    reset_on = config['adaptation'].get('reset_on', 'subject')
    logger.info(f"Frame sampling strategy: {frame_sampling}")
    logger.info(f"Model reset strategy: {reset_on}")
    
    # Update output paths to use run directory
    config['output']['base_dir'] = run_dir
    config['output']['metrics_file'] = "metrics.json"
    config['output']['plots_dir'] = "plots"
    
    # Setup device and optimization
    device = setup_device_and_optimization(logger)
    
    # Load model
    model = load_model(config, device, logger)
    
    # Create adapter
    method = os.path.basename(config_path).split('.')[0]
    adapter = create_adapter(method, model, config, device, logger)
    
    # Create dataset
    dataset = BiovidDataset(config['data']['target_base'], is_target=True)
    logger.info(f"Loaded dataset with {len(dataset.samples)} samples")
    
    # Select subjects and videos
    subjects, all_subjects = select_subjects_and_videos(dataset, config, logger)
    
    # Process each subject
    all_metrics = {}
    all_final_metrics = {}
    
    for subject in tqdm(subjects, desc='Processing subjects'):
        logger.info(f"\nProcessing subject: {subject}")
        
        # Get all videos for this subject
        all_subject_videos = sorted(set(sample['video'] for sample in dataset.samples if sample['subject'] == subject))
        logger.info(f"Found {len(all_subject_videos)} videos for subject {subject}")
        
        # Select specified videos
        if 'video_indices' in config['data']:
            video_indices = config['data']['video_indices']
            if isinstance(video_indices, list):
                subject_videos = [all_subject_videos[i-1] for i in video_indices if 1 <= i <= len(all_subject_videos)]
                logger.info(f"Selected videos with indices {video_indices}: {subject_videos}")
            else:
                logger.warning("video_indices must be a list, using all videos")
                subject_videos = all_subject_videos
        else:
            subject_videos = all_subject_videos
        
        # Process based on sampling strategy
        if frame_sampling == 'mixed':
            subject_metrics, subject_all_batches, batch_features, batch_predictions, batch_true_labels = \
                process_mixed_sampling(subject, subject_videos, dataset, config, adapter, model, device, logger)
            subject_final_metrics = {}
        else:
            result = process_consecutive_sampling(subject, subject_videos, dataset, config, adapter, model, device, logger, reset_on)
            subject_metrics, subject_all_batches, batch_features, batch_predictions, batch_true_labels, subject_final_metrics = result
        
        # Handle subject-level final adaptation
        if reset_on == 'subject' and subject_all_batches:
            subject_final_metrics = handle_subject_level_final_adaptation(
                subject, subject_all_batches, adapter, device, model, config, logger,
                subject_videos, frame_sampling, batch_features, batch_predictions, 
                batch_true_labels, config_path, run_dir
            )
        
        # Store subject metrics
        all_metrics[subject] = subject_metrics
        all_final_metrics[subject] = subject_final_metrics
        
        # Reset model if needed (regular reset, not for final adaptation)
        if reset_on == 'subject' and not config['adaptation'].get('enable_final_adaptation', True):
            adapter.reset()
    
    # Save all metrics
    save_metrics(all_metrics, all_final_metrics, run_dir, config, logger)
    logger.info("Test time adaptation completed!")


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 2:
        print("Usage: python tta.py <config_path>")
        sys.exit(1)
    run_tta(sys.argv[1])
