# losses.py
import torch.nn.functional as F
from embeddings import Embedder

class Loss:
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha

    def __call__(self, model, vision_model, images, target_img_feats):
        # images: [B,3,224,224], target_img_feats: [T,512]
        tif = target_img_feats / target_img_feats.norm(dim=-1, keepdim=True)
        im = Embedder.image_feats(model, vision_model, images)  # [B, seq, 512]
        tif = tif.unsqueeze(0).expand(im.size(0), -1, -1)          # [B, T, 512]
        scores = F.cosine_similarity(im, tif, dim=-1)             # [B, seq]
        cls, patches = scores[:, 0], scores[:, 1:]
        return self.alpha * cls.mean() + (1 - self.alpha) * patches.mean()
