import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image

def warp_image(I_pil: Image.Image, flow: torch.Tensor, device='cuda') -> torch.Tensor:
    to_tensor = transforms.ToTensor()
    I = to_tensor(I_pil).unsqueeze(0).to(device)  # [1, 3, H, W]
    flow = flow.unsqueeze(0).to(device)           # [1, 2, H, W]

    N, C, H, W = I.shape

    # Create mesh grid
    yy, xx = torch.meshgrid(
        torch.arange(H, device=I.device, dtype=I.dtype),
        torch.arange(W, device=I.device, dtype=I.dtype),
        indexing='ij'
    )
    grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)  # (1, H, W, 2)

    # Add flow to base grid
    flow = flow.permute(0, 2, 3, 1)  # (N, H, W, 2)
    grid = grid + flow  # (N, H, W, 2)

    # Normalize grid to [-1, 1]
    grid_x = 2.0 * grid[..., 0] / max(W - 1, 1) - 1.0
    grid_y = 2.0 * grid[..., 1] / max(H - 1, 1) - 1.0
    grid_norm = torch.stack((grid_x, grid_y), dim=-1)  # (N, H, W, 2)

    # Sample using grid_sample
    I_warped = F.grid_sample(I, grid_norm, mode='bilinear', padding_mode='border', align_corners=True)

    return I_warped