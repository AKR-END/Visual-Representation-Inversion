# augmentations.py
import numpy as np
import torch
from torchvision import transforms

class Augmentor:
    def __init__(self, jitter: int = 3, noise: float = 0.1):
        self.jitter = jitter
        self.noise  = noise

    def _jitter(self, x):
        h = x.shape[-1]
        dx, dy = np.random.randint(-self.jitter, self.jitter+1, size=2)
        y = torch.roll(x, shifts=(dx, dy), dims=(-2, -1))
        start = (h - 224) // 2
        return y[..., start:start+224, start:start+224]

    def _noise(self, x):
        return x + torch.rand_like(x) * self.noise

    def __call__(self, img: torch.Tensor, count: int = 1):
        outs = []
        for _ in range(count):
            y = self._jitter(img) if self.jitter else img
            y = self._noise(y)   if self.noise  else y
            outs.append(y)
        return torch.clamp(torch.stack(outs), 0, 1)
