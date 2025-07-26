# embeddings.py
import torch

class Embedder:
    def __init__(self):
        pass

    @staticmethod
    def normalize(x: torch.Tensor, mean, std):
        return (x - torch.Tensor(mean).reshape([1,3,1,1])) / torch.Tensor(std).reshape([1,3,1,1])

    @staticmethod
    def raw_to_real(raw: torch.Tensor):
        return (torch.tanh(raw) + 1.0) / 2.0

    @staticmethod
    def real_to_raw(real: torch.Tensor, eps=1e-5):
        c = torch.clamp(real, eps, 1-eps) * 2 - 1
        return torch.arctanh(c)

    @staticmethod
    def text_feats(model, tokenizer, texts):
        tok = tokenizer(texts).to(model.device)
        return model.encode_text(tok)

    @staticmethod
    def image_feats(model, vision_model, batch: torch.Tensor):
        batch = batch.to(model.device)
        vision_model.eval()
        with torch.no_grad():
            out = vision_model.vision_model(
                pixel_values=batch,
                output_hidden_states=True,
                return_dict=True,
                interpolate_pos_encoding=True
            )
        seq = out.hidden_states[-1]
        proj = vision_model.visual_projection
        emb  = proj(seq)  # [B, tokens, dim]
        return emb / emb.norm(dim=-1, keepdim=True)
