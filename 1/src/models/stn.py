import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedSpatialTransformer(nn.Module):
    """Enhanced Spatial Transformer Network for ROI extraction"""
    def __init__(self, stn_id=0):
        super(EnhancedSpatialTransformer, self).__init__()
        self.stn_id = stn_id
        
        # Localization network
        self.localization = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Regressor for affine transformation parameters
        self.fc_loc = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(128, 6)  # 6 parameters for affine transform
        )
        
        self._initialize_weights()

    def _initialize_weights(self):
        # Initialize biases to focus on different image regions based on STN ID
        if self.stn_id == 0:  # Wrist bones
            init_bias = [0.8, 0.0, -0.4, 0.0, 0.8, -0.4]  # Top-left region
        elif self.stn_id == 1:  # Distal metacarpals
            init_bias = [0.8, 0.0, 0.0, 0.0, 0.8, 0.0]    # Center region
        elif self.stn_id == 2:  # Proximal phalanges
            init_bias = [0.8, 0.0, 0.4, 0.0, 0.8, 0.4]    # Top-right region
        elif self.stn_id == 3:  # Distal phalanges
            init_bias = [0.8, 0.0, -0.4, 0.0, 0.8, 0.4]   # Bottom-left region
        else:  # Radius and ulna
            init_bias = [0.8, 0.0, 0.4, 0.0, 0.8, -0.4]   # Bottom-right region
            
        self.fc_loc[3].bias.data.copy_(torch.tensor(init_bias, dtype=torch.float))

    def forward(self, x):
        # Feature extraction
        xs = self.localization(x)
        xs = xs.view(x.size(0), -1)
        
        # Predict transformation parameters
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)
        
        # Generate 50x50 ROI grid
        grid = F.affine_grid(theta, torch.Size([x.size(0), 3, 50, 50]), align_corners=False)
        x_roi = F.grid_sample(x, grid, align_corners=False)
        
        return x_roi, theta