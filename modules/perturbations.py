# perturbations.py
import torch
import torch.nn.functional as F

class PerturbationManager:
    def __init__(self, resolutions, gens=1, device="cuda"):
        self.device      = device
        self.resolutions = resolutions
        self.gens        = gens
        self.perts       = []

    def init(self):
        self.perts = [
            torch.zeros((self.gens, 3, r, r), device=self.device, requires_grad=True)
            for r in self.resolutions
        ]
        return self.perts

    def compose(self, target_size, mode="bicubic"):
        out = 0
        for p in self.perts:
            m = 'nearest' if p.shape[-1] == 1 else mode
            out = out + F.interpolate(p, size=(target_size, target_size), mode=m)
        return out
