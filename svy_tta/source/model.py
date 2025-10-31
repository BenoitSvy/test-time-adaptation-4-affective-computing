import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights

def replace_batchnorm_with_instancenorm(model):
    """
    Replace all BatchNorm2d layers with InstanceNorm2d layers in the given model.
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            # Create a new InstanceNorm2d layer with the same parameters as the BatchNorm2d layer
            instance_norm = nn.InstanceNorm2d(
                num_features=module.num_features,
                eps=module.eps,
                momentum=module.momentum,
                affine=module.affine,
                track_running_stats=False  # InstanceNorm does not track running stats
            )
            
            # Copy weights and bias if affine=True
            if module.affine:
                instance_norm.weight.data = module.weight.data.clone()
                instance_norm.bias.data = module.bias.data.clone()
            
            # Replace the BatchNorm2d layer in the parent module with the InstanceNorm2d layer
            parent_name = '.'.join(name.split('.')[:-1])
            child_name = name.split('.')[-1]
            
            if parent_name:
                parent = dict(model.named_modules())[parent_name]
                setattr(parent, child_name, instance_norm)
            else:
                setattr(model, child_name, instance_norm)
    
    return model

class PainRecognitionModel(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True, normalization_type: str = "batchnorm"):
        super().__init__()
        
        # Validate normalization type
        if normalization_type not in ["batchnorm", "instancenorm"]:
            raise ValueError(f"normalization_type must be 'batchnorm' or 'instancenorm', got {normalization_type}")
        
        # Load pretrained ResNet18 with new weights parameter
        if pretrained:
            weights = ResNet18_Weights.IMAGENET1K_V1
        else:
            weights = None
        self.backbone = models.resnet18(weights=weights)
        
        # Replace BatchNorm with InstanceNorm if requested
        if normalization_type == "instancenorm":
            self.backbone = replace_batchnorm_with_instancenorm(self.backbone)
        
        # Replace the final fully connected layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)
        
        # Store the used normalization type
        self.normalization_type = normalization_type
        
    def forward(self, x):
        return self.backbone(x)
    
    def get_features(self, x):
        """Extract features before the final classification layer"""
        features = []
        def hook_fn(module, input, output):
            features.append(output)
        
        handle = self.backbone.layer4.register_forward_hook(hook_fn)
        _ = self.forward(x)
        handle.remove()
        
        return features[0].view(features[0].size(0), -1) 