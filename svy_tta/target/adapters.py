"""
Test-Time Adaptation adapters for pain recognition.
Each adapter implements a different TTA strategy.
"""

import os
import copy
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List
from torchvision import transforms


def get_model_path(config: Dict) -> str:
    """Build model path from configuration"""
    if 'source_model_dir' in config['model']:
        # New approach: build path from directory and normalization type
        model_dir = config['model']['source_model_dir']
        normalization_type = config['model'].get('normalization_type', 'batchnorm')
        model_filename = f"best_model_{normalization_type}.pth"
        model_path = os.path.join(model_dir, model_filename)
    elif 'source_model_path' in config['model']:
        # Backward compatibility: use explicit path
        model_path = config['model']['source_model_path']
    else:
        raise ValueError("Either 'source_model_dir' or 'source_model_path' must be specified in config")
    
    return model_path


def get_tta_transforms(gaussian_std: float = 0.005, soft=False):
    """Get the test-time augmentation transforms."""
    tta_transforms = transforms.Compose([
        transforms.ColorJitter(
            brightness=[0.8, 1.2] if soft else [0.6, 1.4],
            contrast=[0.85, 1.15] if soft else [0.7, 1.3],
            saturation=[0.75, 1.25] if soft else [0.5, 1.5],
            hue=[-0.03, 0.03] if soft else [-0.06, 0.06]
        ),
        transforms.RandomAffine(
            degrees=[-8, 8] if soft else [-15, 15],
            translate=(1/16, 1/16),
            scale=(0.95, 1.05) if soft else (0.9, 1.1)
        ),
        transforms.GaussianBlur(kernel_size=5, sigma=[0.001, 0.25] if soft else [0.001, 0.5]),
        transforms.RandomHorizontalFlip(p=0.5)
    ])
    return tta_transforms


def update_ema_variables(ema_model, model, alpha_teacher):
    """Update the EMA model parameters."""
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data[:] = alpha_teacher * ema_param[:].data[:] + (1 - alpha_teacher) * param[:].data[:]
    return ema_model


class BaseAdapter:
    """Base class for all TTA adapters"""
    
    def __init__(self, model: nn.Module, config: Dict, logger):
        self.model = model
        self.config = config
        self.logger = logger
        self.device = next(model.parameters()).device
        
    def adapt(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Adapt model on a single batch and return predictions"""
        raise NotImplementedError
        
    def final_adapt(self, batches: List[Dict[str, torch.Tensor]]) -> List[torch.Tensor]:
        """Perform final adaptation on all batches and return predictions for all"""
        raise NotImplementedError
        
    def reset(self):
        """Reset model to source weights"""
        raise NotImplementedError


class SourceOnlyAdapter(BaseAdapter):
    """No adaptation - just use source model"""
    
    def adapt(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            images = batch['image'].to(self.device, non_blocking=True)
            return self.model(images)
    
    def final_adapt(self, batches: List[Dict[str, torch.Tensor]]) -> List[torch.Tensor]:
        """For source-only, final adaptation is just evaluation without any adaptation"""
        self.model.eval()
        all_outputs = []
        with torch.no_grad():
            for batch in batches:
                images = batch['image'].to(self.device, non_blocking=True)
                outputs = self.model(images)
                all_outputs.append(outputs)
        return all_outputs
    
    def reset(self):
        pass


class BatchNormAdapter(BaseAdapter):
    """Adapt using BatchNorm statistics"""
    
    def __init__(self, model: nn.Module, config: Dict, logger):
        super().__init__(model, config, logger)
        self.use_running_stats = config['adaptation'].get('use_running_stats', True)
        
        # Configure all BatchNorm layers at startup
        for module in self.model.modules():
            if isinstance(module, nn.BatchNorm2d):
                if self.use_running_stats:
                    # Standard mode: accumulate running stats and use them in eval
                    module.track_running_stats = True
                    module.momentum = 0.1  # Standard momentum for accumulation
                else:
                    # Batch-only mode: use only current batch stats
                    module.track_running_stats = False
                    module.momentum = None
                module.eps = 1e-5
        
        self.logger.info(f"BatchNorm adapter: use_running_stats = {self.use_running_stats}")
        
    def adapt(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Ensure images are on GPU
        images = batch['image'].to(self.device, non_blocking=True)
        
        if self.use_running_stats:
            # Mode with running stats: use train mode to calculate AND accumulate stats
            # Running stats are automatically updated during forward pass
            self.model.train()
            with torch.no_grad():
                outputs = self.model(images)
            # Important: return to eval mode to maintain consistency
            self.model.eval()
        else:
            # Batch-only mode: use current batch stats only
            self.model.train()
            with torch.no_grad():
                outputs = self.model(images)
        
        return outputs
    
    def final_adapt(self, batches: List[Dict[str, torch.Tensor]]) -> List[torch.Tensor]:
        """Final evaluation: evaluate on all batches with the current model state"""
        self.logger.info(f"BatchNorm final evaluation on {len(batches)} batches (use_running_stats={self.use_running_stats})")
        
        if self.use_running_stats:
            # Mode with running stats: use accumulated stats
            self.model.eval() 
        else:
            # Batch-only mode: calculate stats on each batch
            self.model.train()
            
        all_outputs = []
        with torch.no_grad():
            for batch in batches:
                images = batch['image'].to(self.device, non_blocking=True)
                outputs = self.model(images)
                all_outputs.append(outputs)
        
        return all_outputs
    
    def reset(self):
        self.logger.info("Resetting model to source weights")
        model_path = get_model_path(self.config)
        checkpoint = torch.load(model_path)
        
        # Check if the checkpoint contains a full training state or just model weights
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
            
        # Re-apply BatchNorm configuration after reset
        for module in self.model.modules():
            if isinstance(module, nn.BatchNorm2d):
                if self.use_running_stats:
                    module.track_running_stats = True
                    module.momentum = 0.1
                else:
                    module.track_running_stats = False
                    module.momentum = None
                module.eps = 1e-5


class TentAdapter(BaseAdapter):
    """TENT: Test Entropy Minimization"""
    
    def __init__(self, model: nn.Module, config: Dict, logger):
        super().__init__(model, config, logger)
        self.optimizer = torch.optim.SGD(
            [p for n, p in self.model.named_parameters() if 'bn' in n],
            lr=config['adaptation']['lr'],
            momentum=config['adaptation']['momentum']
        )
        self.epochs_per_batch = config['adaptation'].get('epochs_per_batch', 1)
        self.logger.info(f"TENT adapter: epochs_per_batch = {self.epochs_per_batch}")
        
    def adapt(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        self.model.train()  # Important for BatchNorm
        
        # Ensure images are on GPU
        images = batch['image'].to(self.device, non_blocking=True)
        
        # Train for multiple epochs on this batch
        for epoch in range(self.epochs_per_batch):
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            
            # Calculate entropy and loss
            probs = F.softmax(outputs, dim=1)
            entropy = -(probs * torch.log(probs + 1e-6)).sum(1).mean()
            loss = entropy * self.config['adaptation']['entropy_weight']
            
            # Backpropagation
            loss.backward()
            self.optimizer.step()
            
            # Clear memory after each epoch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            if epoch == 0:  # Log only first epoch to avoid spam
                self.logger.debug(f"TENT training - Epoch {epoch+1}/{self.epochs_per_batch}, Loss: {loss.item():.4f}")
        
        # Return outputs in eval mode for inference
        self.model.eval()
        with torch.no_grad():
            return self.model(images)
    
    def final_adapt(self, batches: List[Dict[str, torch.Tensor]]) -> List[torch.Tensor]:
        """Final evaluation: evaluate on all batches with the current model state"""
        self.logger.info(f"TENT final evaluation on {len(batches)} batches")
        
        # Evaluation phase: evaluate on all batches with current model state
        self.model.eval()
        all_outputs = []
        with torch.no_grad():
            for batch in batches:
                images = batch['image'].to(self.device, non_blocking=True)
                outputs = self.model(images)
                all_outputs.append(outputs)
        
        return all_outputs
    
    def reset(self):
        self.logger.info("Resetting model to source weights")
        model_path = get_model_path(self.config)
        checkpoint = torch.load(model_path)
        
        # Check if the checkpoint contains a full training state or just model weights
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)


class OracleAdapter(BaseAdapter):
    """Oracle adapter that uses supervised learning with true target labels"""
    
    def __init__(self, model, config, device, logger):
        # Note: different signature for backward compatibility
        self.model = model
        self.config = config
        self.device = device
        self.logger = logger
        
        # Setup optimizer for fine-tuning
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['adaptation']['optimizer']['lr'],
            weight_decay=config['adaptation']['optimizer']['weight_decay']
        )
        self.criterion = nn.CrossEntropyLoss()
        
        # Store initial weights for potential reset
        self.initial_state = copy.deepcopy(self.model.state_dict())
        
        self.logger.info("Oracle adapter initialized with supervised learning")
        self.logger.info(f"Learning rate: {config['adaptation']['optimizer']['lr']}")
        self.logger.info(f"Weight decay: {config['adaptation']['optimizer']['weight_decay']}")
        self.logger.info(f"Epochs per video: {config['adaptation']['epochs_per_video']}")
    
    def adapt(self, batch):
        """Perform supervised fine-tuning on the batch using true labels"""
        images = batch['image']
        labels = batch['label']
        
        # Train for specified number of epochs on this batch
        self.model.train()
        for epoch in range(self.config['adaptation']['epochs_per_video']):
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            if epoch == 0:  # Log only first epoch to avoid spam
                self.logger.debug(f"Oracle training - Epoch {epoch+1}/{self.config['adaptation']['epochs_per_video']}, Loss: {loss.item():.4f}")
        
        # Get final predictions after training
        self.model.eval()
        with torch.no_grad():
            final_outputs = self.model(images)
        
        return final_outputs
    
    def final_adapt(self, batches):
        """Final evaluation: evaluate on all batches with the current model state"""
        self.logger.info(f"Oracle final evaluation on {len(batches)} batches")
        
        # Evaluation phase: evaluate on all batches with current model state
        self.model.eval()
        all_outputs = []
        with torch.no_grad():
            for batch in batches:
                images = batch['image'].to(self.device, non_blocking=True)
                outputs = self.model(images)
                all_outputs.append(outputs)
        
        return all_outputs
    
    def reset(self):
        """Reset model to initial weights"""
        self.model.load_state_dict(self.initial_state)
        self.logger.info("Oracle model reset to initial weights")


class CottaAdapter(BaseAdapter):
    """CoTTA: Continual Test-Time Adaptation"""
    
    def __init__(self, model: nn.Module, config: Dict, logger):
        super().__init__(model, config, logger)
        
        # Configuration CoTTA
        self.mt_alpha = config['adaptation'].get('mt_alpha', 0.99)  # EMA decay
        self.rst_m = config['adaptation'].get('rst_m', 0.1)        # Restore probability
        self.ap = config['adaptation'].get('ap', 0.9)              # Adaptation threshold
        self.epochs_per_batch = config['adaptation'].get('epochs_per_batch', 1)
        
        # Create EMA and anchor models
        self.model_ema = copy.deepcopy(model)
        self.model_anchor = copy.deepcopy(model)
        for param in self.model_ema.parameters():
            param.detach_()
            
        # Save initial state
        self.model_state = copy.deepcopy(model.state_dict())
        
        # Configure transformations
        self.transform = get_tta_transforms()
        
        # Configure optimizer
        self.optimizer = torch.optim.SGD(
            [p for n, p in self.model.named_parameters() if 'bn' in n],
            lr=config['adaptation']['lr'],
            momentum=config['adaptation']['momentum']
        )
        
        self.logger.info(f"CoTTA adapter: epochs_per_batch = {self.epochs_per_batch}")
        
    def adapt(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        self.model.train()
        images = batch['image'].to(self.device, non_blocking=True)
        
        # Train for multiple epochs on this batch
        for epoch in range(self.epochs_per_batch):
            # Prediction from anchor model
            with torch.no_grad():
                anchor_prob = F.softmax(self.model_anchor(images), dim=1).max(1)[0]
                standard_ema = self.model_ema(images)
            
            # Predictions with augmentations
            N = 32  # Number of augmentations
            outputs_emas = []
            for _ in range(N):
                aug_images = self.transform(images)
                with torch.no_grad():
                    outputs_ = self.model_ema(aug_images)
                outputs_emas.append(outputs_)
            
            # Select EMA output
            if anchor_prob.mean(0) < self.ap:
                outputs_ema = torch.stack(outputs_emas).mean(0)
            else:
                outputs_ema = standard_ema
            
            # Update student model
            outputs = self.model(images)
            loss = -(F.softmax(outputs_ema, dim=1) * F.log_softmax(outputs, dim=1)).sum(1).mean()
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update teacher model
            self.model_ema = update_ema_variables(self.model_ema, self.model, self.mt_alpha)
            
            # Stochastic restoration
            for nm, m in self.model.named_modules():
                for npp, p in m.named_parameters():
                    if npp in ['weight', 'bias'] and p.requires_grad:
                        mask = (torch.rand(p.shape) < self.rst_m).float().to(self.device)
                        with torch.no_grad():
                            p.data = self.model_state[f"{nm}.{npp}"] * mask + p * (1.-mask)
            
            if epoch == 0:  # Log only first epoch to avoid spam
                self.logger.debug(f"CoTTA training - Epoch {epoch+1}/{self.epochs_per_batch}, Loss: {loss.item():.4f}")
        
        # Return predictions in eval mode
        self.model.eval()
        with torch.no_grad():
            return self.model(images)
    
    def final_adapt(self, batches: List[Dict[str, torch.Tensor]]) -> List[torch.Tensor]:
        """Final evaluation: evaluate on all batches with the current model state"""
        self.logger.info(f"CoTTA final evaluation on {len(batches)} batches")
        
        # Evaluation phase: evaluate on all batches with current model state
        self.model.eval()
        all_outputs = []
        with torch.no_grad():
            for batch in batches:
                images = batch['image'].to(self.device, non_blocking=True)
                outputs = self.model(images)
                all_outputs.append(outputs)
        
        return all_outputs
    
    def reset(self):
        self.logger.info("Resetting model to source weights")
        model_path = get_model_path(self.config)
        checkpoint = torch.load(model_path)
        
        # Check if the checkpoint contains a full training state or just model weights
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)


class ViTTAAdapter(BaseAdapter):
    """ViTTA: Video Test-Time Adaptation with temporal consistency"""
    
    def __init__(self, model: nn.Module, config: Dict, logger):
        super().__init__(model, config, logger)
        
        # ViTTA specific parameters
        self.lr = config['adaptation']['lr']
        self.momentum = config['adaptation']['momentum']
        self.weight_decay = config['adaptation']['weight_decay']
        self.n_epoch_adapat = config['adaptation']['n_epoch_adapat']
        
        # Video-level adaptation parameters
        self.batch_selection = config['adaptation']['batch_selection']  # "consecutive" or "random"
        
        # Loss weights
        self.lambda_consistency = config['adaptation']['lambda_consistency']
        self.lambda_alignment = config['adaptation']['lambda_alignment']
        self.lambda_entropy = config['adaptation']['lambda_entropy']
        
        # BatchNorm adaptation
        self.update_only_bn_affine = config['adaptation']['update_only_bn_affine']
        self.fix_BNS = config['adaptation']['fix_BNS']
        
        # Chosen blocks for alignment regularization
        self.chosen_blocks = config['adaptation']['chosen_blocks']
        
        # Setup optimizer
        if self.update_only_bn_affine:
            # Only update BatchNorm affine parameters
            params = []
            for name, param in self.model.named_parameters():
                if 'bn' in name and ('weight' in name or 'bias' in name):
                    params.append(param)
            self.optimizer = torch.optim.SGD(
                params, lr=self.lr, momentum=self.momentum, weight_decay=self.weight_decay
            )
        else:
            # Update all parameters
            self.optimizer = torch.optim.SGD(
                self.model.parameters(), lr=self.lr, momentum=self.momentum, weight_decay=self.weight_decay
            )
        
        # Store source model state for alignment
        self.source_model_state = copy.deepcopy(model.state_dict())
        
        self.logger.info(f"ViTTA adapter initialized with {self.n_epoch_adapat} adaptation epochs")
        self.logger.info(f"Batch selection: {self.batch_selection}")
        self.logger.info(f"Loss weights - Consistency: {self.lambda_consistency}, Alignment: {self.lambda_alignment}, Entropy: {self.lambda_entropy}")
    
    def _compute_temporal_consistency_loss(self, batch_outputs):
        """Compute temporal consistency loss between different batches of the same video"""
        if len(batch_outputs) < 2:
            return torch.tensor(0.0).to(self.device)
        
        # Compute softmax for each batch
        softmaxs = [F.softmax(outputs, dim=1) for outputs in batch_outputs]
        
        # Compute average softmax across all batches
        avg_softmax = torch.stack(softmaxs, dim=0).mean(0)
        
        # Compute L1 loss between each batch and average
        loss_consis = sum([
            F.l1_loss(softmaxs[i], avg_softmax) 
            for i in range(len(softmaxs))
        ]) / len(softmaxs)
        
        return loss_consis
    
    def _compute_alignment_loss(self):
        """Compute alignment loss between current model and source model"""
        loss_align = torch.tensor(0.0).to(self.device)
        
        # Compute L2 loss between current and source parameters for chosen blocks
        for name, param in self.model.named_parameters():
            if any(block in name for block in self.chosen_blocks):
                if name in self.source_model_state:
                    source_param = self.source_model_state[name]
                    loss_align += F.mse_loss(param, source_param)
        
        return loss_align
    
    def _compute_entropy_loss(self, outputs):
        """Compute entropy minimization loss to increase prediction confidence"""
        probs = F.softmax(outputs, dim=1)
        entropy = -(probs * torch.log(probs + 1e-6)).sum(1).mean()
        return entropy
    
    def adapt_video(self, video_batches: List[Dict[str, torch.Tensor]], subject: str = None, video_name: str = None) -> List[torch.Tensor]:
        """Adapt model using all batches from a video with temporal consistency"""
        self.model.train()
        
        # Fix BatchNorm statistics if specified
        if self.fix_BNS:
            for m in self.model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.eval()
        
        # Sort batches if consecutive selection
        if self.batch_selection == "consecutive":
            # Keep original order (frames are already sorted)
            pass
        elif self.batch_selection == "random":
            # Shuffle batches randomly
            random.shuffle(video_batches)
        
        # Initialize loss tracking
        epoch_losses = {
            'consistency': [],
            'alignment': [],
            'entropy': [],
            'total': []
        }
        
        # Perform multiple epochs of adaptation on the entire video
        for epoch in range(self.n_epoch_adapat):
            self.optimizer.zero_grad()
            
            # Forward pass on all batches
            batch_outputs = []
            total_entropy_loss = torch.tensor(0.0).to(self.device)
            
            for batch in video_batches:
                images = batch['image'].to(self.device, non_blocking=True)
                
                # Forward pass
                outputs = self.model(images)
                batch_outputs.append(outputs)
                
                # Compute entropy loss for this batch
                entropy_loss = self._compute_entropy_loss(outputs)
                total_entropy_loss += entropy_loss
            
            # Compute temporal consistency loss
            consistency_loss = self._compute_temporal_consistency_loss(batch_outputs)
            
            # Compute alignment loss
            alignment_loss = self._compute_alignment_loss()
            
            # Average entropy loss
            avg_entropy_loss = total_entropy_loss / len(video_batches)
            
            # Combine all losses
            total_loss = (
                self.lambda_consistency * consistency_loss +
                self.lambda_alignment * alignment_loss +
                self.lambda_entropy * avg_entropy_loss
            )
            
            # Track losses
            epoch_losses['consistency'].append(consistency_loss.item())
            epoch_losses['alignment'].append(alignment_loss.item())
            epoch_losses['entropy'].append(avg_entropy_loss.item())
            epoch_losses['total'].append(total_loss.item())
            
            # Backward pass
            total_loss.backward()
            self.optimizer.step()
            
            # Clear memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            if epoch == 0:  # Log only first epoch to avoid spam
                self.logger.debug(f"ViTTA video adaptation - Epoch {epoch+1}/{self.n_epoch_adapat}")
                self.logger.debug(f"Loss Consistency: {consistency_loss.item():.4f}")
                self.logger.debug(f"Loss Alignment: {alignment_loss.item():.4f}")
                self.logger.debug(f"Loss Entropy: {avg_entropy_loss.item():.4f}")
        
        # Plot losses if subject and video_name are provided
        if subject is not None and video_name is not None:
            self._save_loss_data(epoch_losses, subject, video_name)
        
        # Return predictions for all batches
        self.model.eval()
        all_outputs = []
        with torch.no_grad():
            for batch in video_batches:
                images = batch['image'].to(self.device, non_blocking=True)
                outputs = self.model(images)
                all_outputs.append(outputs)
        
        return all_outputs
    
    def _save_loss_data(self, epoch_losses: Dict[str, List[float]], subject: str, video_name: str):
        """Save ViTTA loss data and optionally create plots"""
        import json
        import matplotlib.pyplot as plt
        
        # Check if loss plotting/saving is enabled
        save_loss_plots = self.config['output'].get('save_loss_plots', True)
        save_loss_data = self.config['output'].get('save_loss_data', True)
        
        if not save_loss_plots and not save_loss_data:
            return
        
        # Create plots directory if it doesn't exist
        plots_dir = os.path.join(self.config['output']['base_dir'], 'loss_plots')
        os.makedirs(plots_dir, exist_ok=True)
        
        # Save loss data as JSON if enabled
        if save_loss_data:
            epochs = list(range(1, len(epoch_losses['total']) + 1))
            loss_data = {
                'subject': subject,
                'video_name': video_name,
                'epochs': epochs,
                'losses': epoch_losses,
                'weights': {
                    'lambda_consistency': self.lambda_consistency,
                    'lambda_alignment': self.lambda_alignment,
                    'lambda_entropy': self.lambda_entropy
                }
            }
            
            json_filename = f'vitta_losses_{subject}_{video_name}.json'
            json_path = os.path.join(plots_dir, json_filename)
            with open(json_path, 'w') as f:
                json.dump(loss_data, f, indent=2)
            
            self.logger.info(f"ViTTA loss data saved: {json_path}")
        
        # Create and save plots if enabled
        if save_loss_plots:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'ViTTA Losses - Subject: {subject}, Video: {video_name}', fontsize=16)
            
            epochs = list(range(1, len(epoch_losses['total']) + 1))
            
            # Plot individual losses
            ax1.plot(epochs, epoch_losses['consistency'], 'b-o', linewidth=2, markersize=6)
            ax1.set_title('Temporal Consistency Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss Value')
            ax1.grid(True, alpha=0.3)
            
            ax2.plot(epochs, epoch_losses['alignment'], 'r-o', linewidth=2, markersize=6)
            ax2.set_title('Source-Target Alignment Loss')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss Value')
            ax2.grid(True, alpha=0.3)
            
            ax3.plot(epochs, epoch_losses['entropy'], 'g-o', linewidth=2, markersize=6)
            ax3.set_title('Entropy Minimization Loss')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Loss Value')
            ax3.grid(True, alpha=0.3)
            
            ax4.plot(epochs, epoch_losses['total'], 'purple', linewidth=3, marker='s', markersize=8)
            ax4.set_title('Combined Loss')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Loss Value')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save the plot
            plot_filename = f'vitta_losses_{subject}_{video_name}.png'
            plot_path = os.path.join(plots_dir, plot_filename)
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"ViTTA loss plot saved: {plot_path}")
    
    def adapt(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Single batch adaptation (for compatibility with existing framework)"""
        self.model.train()
        
        if self.fix_BNS:
            for m in self.model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.eval()
        
        images = batch['image'].to(self.device, non_blocking=True)
        
        # Single forward pass
        outputs = self.model(images)
        
        # Compute entropy loss
        entropy_loss = self._compute_entropy_loss(outputs)
        
        # Compute alignment loss
        alignment_loss = self._compute_alignment_loss()
        
        # Combine losses
        total_loss = self.lambda_alignment * alignment_loss + self.lambda_entropy * entropy_loss
        
        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        # Return predictions in eval mode
        self.model.eval()
        with torch.no_grad():
            return self.model(images)
    
    def final_adapt(self, batches: List[Dict[str, torch.Tensor]]) -> List[torch.Tensor]:
        """Final evaluation: evaluate on all batches with the current model state"""
        self.logger.info(f"ViTTA final evaluation on {len(batches)} batches")
        
        # Evaluation phase: evaluate on all batches with current model state
        self.model.eval()
        all_outputs = []
        with torch.no_grad():
            for batch in batches:
                images = batch['image'].to(self.device, non_blocking=True)
                outputs = self.model(images)
                all_outputs.append(outputs)
        
        return all_outputs
    
    def reset(self):
        """Reset model to source weights"""
        self.logger.info("Resetting model to source weights")
        model_path = get_model_path(self.config)
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Check if the checkpoint contains a full training state or just model weights
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

