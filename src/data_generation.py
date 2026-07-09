"""
Data generation function
"""

import torch
from torch import pi
import numpy as np

def generate_smiley(n_samples:int = 2000,
                    variance_left_eye:float = 0.1,
                    variance_right_eye:float = 0.1,
                    position_left_eye:torch.Tensor|None = None,
                    position_right_eye:torch.Tensor|None = None
                   ) -> tuple[torch.Tensor, np.ndarray]:
    """
    Create data resembling a smiley face. You can change parameters to move and 
    change size of each eye separately.

    Returns a torch.tensor of size (n_samples, 2)
    """
    if position_left_eye is None:
        position_left_eye = torch.tensor([-0.5, 0.5])

    if position_right_eye is None:
        position_right_eye = torch.tensor([0.5, 0.5])

    # Split the sample: 1/4 for each eye and the other half for the mouth
    n_points = n_samples // 4
    
    # Eyes (Gaussians)
    left_eye = torch.randn(n_points, 2) * variance_left_eye + position_left_eye
    right_eye = torch.randn(n_points, 2) * variance_right_eye + position_right_eye
    
    # Mouth
    n_mouth =  2 * n_points
    theta = torch.rand(n_mouth) * pi  
    r = 0.6 + torch.randn(n_mouth) * 0.05

    # Transform into cartesian coordinates
    mouth_x = r * torch.cos(theta)
    mouth_y = -r * torch.sin(theta) + 0.1
    mouth = torch.stack([mouth_x, mouth_y],dim=1)

    data = torch.cat([left_eye, right_eye, mouth], dim=0)
    y = np.repeat([0, 1, 2], [n_points, n_points, n_mouth])

    # Shuffle data
    idx = torch.randperm(data.size(0))
    return data[idx], y[idx]
