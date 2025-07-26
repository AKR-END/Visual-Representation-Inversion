# models.py
import clip
import open_clip
import torch
from transformers import CLIPModel

class ModelLoader:
    def __init__(self, device: str = "cuda", download_root: str = "/scratch/akr"):
        self.device = device
        self.download_root = download_root

    def load(self, specs):
        """
        specs: List of (model_str, data_str)
        returns: list of model‐tuples
        """
        out = []
        for model_str, data_str in specs:
            if data_str:
                m, _, proc = open_clip.create_model_and_transforms(model_str, pretrained=data_str)
                tok = open_clip.get_tokenizer(model_str)
                m.to(self.device).eval()
                mean = proc.transforms[-1].mean
                std  = proc.transforms[-1].std
                out.append((m, tok, mean, std))
            else:
                name = model_str.split("OpenAI-")[1]
                m, proc = clip.load(name, download_root=self.download_root)
                vm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32",
                                               cache_dir=self.download_root).to(self.device)
                m.to(self.device).eval()
                tok = clip.tokenize
                mean = proc.transforms[-1].mean
                std  = proc.transforms[-1].std
                out.append((m, tok, vm, mean, std))
        return out
