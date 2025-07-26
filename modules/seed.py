# seed.py
import torch
import numpy as np

class Seeder:
    def __init__(self, seed: int = 0, harsh: bool = False):
        self.seed = seed
        self.harsh = harsh

    def apply(self):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)
        torch.backends.cudnn.benchmark = True
        if self.harsh:
            torch.backends.cudnn.enabled = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

