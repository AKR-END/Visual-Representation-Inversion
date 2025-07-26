import torch
import numpy as np
import torch.nn.functional as F

class Perturbations:
    def __init__(self, resolutions):
        self.resolutions = resolutions

    def generate_perturbations(self, type="vanilla"):
        if type == "vanilla":
            return [torch.tensor(
                        0.0 * (np.random.rand(*(1, 3, res, res)) * 2 - 1),
                        dtype=torch.float32,
                        device="cuda",
                        requires_grad=True
                    ) 
                    for res in self.resolutions]
        
    def compute_total_perturbation(self, perturbations, large_resolution):
        total_perturbation = 0.0
        for i,p in enumerate(perturbations):
            upscaled_perturbation_now = F.interpolate(p, size=(large_resolution, large_resolution), mode='bicubic' if self.resolutions[i] > 1 else 'nearest')
            total_perturbation += upscaled_perturbation_now
        return total_perturbation