import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet18_Weights

from .stn import EnhancedSpatialTransformer

class STResNetWithFeatureFusion(nn.Module):
    """Complete Bone Age Assessment Model with Feature Fusion"""
    def __init__(self, num_stn=5, pretrained=True):
        super(STResNetWithFeatureFusion, self).__init__()
        self.num_stn = num_stn
        
        # Create multiple parallel Spatial Transformers
        self.stns = nn.ModuleList([EnhancedSpatialTransformer(i) for i in range(num_stn)])
        
        # Load pre-trained ResNet18
        self.resnet = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Save original first layer parameters
        original_conv1 = self.resnet.conv1
        original_out_channels = original_conv1.out_channels
        
        # Create new first convolutional layer
        self.resnet.conv1 = nn.Conv2d(
            num_stn * 3,  # New input channels
            original_out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=original_conv1.bias is not None
        )
        
        # Weight initialization: copy pre-trained weights to new channels
        with torch.no_grad():
            new_weight = original_conv1.weight.data.repeat(1, num_stn, 1, 1) / num_stn
            self.resnet.conv1.weight.copy_(new_weight)
            if original_conv1.bias is not None:
                self.resnet.conv1.bias.copy_(original_conv1.bias)
        
        # Remove the final fully connected layer
        self.feature_extractor = nn.Sequential(*list(self.resnet.children())[:-2])
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Region feature reduction (simulating weighted averaging and dimensionality reduction)
        self.region_feature_reduction = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(True)
        )
        
        # Multi-modal regression head: image features + gender + chronological age
        self.regression_head = nn.Sequential(
            nn.Linear(128 + 2, 64),  # 128-dim image features + 2-dim metadata
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)  # Output bone age prediction
        )

    def forward(self, image, male, chronological_age):
        batch_size = image.size(0)
        
        # Get ROIs from each STN
        rois = []
        transformation_params = []
        
        for stn in self.stns:
            roi, theta = stn(image)  # Correctly receive both return values
            rois.append(roi)
            transformation_params.append(theta)
        
        # Concatenate all ROIs [batch, 15, 50, 50]
        combined_rois = torch.cat(rois, dim=1)
        
        # Extract features using ResNet
        features = self.feature_extractor(combined_rois)
        
        # Global average pooling
        global_features = self.global_avg_pool(features)
        global_features = global_features.view(batch_size, -1)
        
        # Region feature reduction
        reduced_features = self.region_feature_reduction(global_features)
        
        # Prepare multi-modal input: image features + gender + chronological age
        metadata = torch.stack([male, chronological_age], dim=1)
        combined_features = torch.cat([reduced_features, metadata], dim=1)
        
        # Final regression prediction
        predicted_age = self.regression_head(combined_features).squeeze()
        
        return predicted_age, transformation_params