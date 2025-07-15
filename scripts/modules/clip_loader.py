import torch
import open_clip
import clip
from transformers import CLIPModel

def load_models_and_tokenizers(models_to_load):
    models_and_tokenizers = []
    for model_str, data_str in models_to_load:

        print(f"Loading {model_str} on data {data_str}")

        if data_str is not None:  # openclip models
            model, _, preprocess = open_clip.create_model_and_transforms(model_str, pretrained=data_str)
            model.to("cuda")
            tokenizer = open_clip.get_tokenizer(model_str)

            print(f"Loaded {model_str} {preprocess}")

            mean = preprocess.transforms[-1].mean
            std = preprocess.transforms[-1].std

            models_and_tokenizers.append((model, tokenizer, mean, std))

        else:  # clip models
            model, preprocess = clip.load(model_str.split("OpenAI-")[1], download_root="/scratch/akr")
            vision_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir="/scratch/akr").to("cuda")
            model.cuda().eval()
            tokenizer = clip.tokenize

            print(f"Loaded {model_str} {preprocess}")

            mean = preprocess.transforms[-1].mean
            std = preprocess.transforms[-1].std

            models_and_tokenizers.append((model, tokenizer, vision_model, mean, std))
    return models_and_tokenizers

def normalize_for_clip(x, mean, std):
  return (x - torch.Tensor(mean).reshape([1,3,1,1]).to("cuda")) / torch.Tensor(std).reshape([1,3,1,1]).to("cuda")

def raw_to_real_image(raw_image):
  return (torch.tanh(raw_image)+1.0)/2.0

def real_to_raw_image(real_image,eps=1e-5):
  tanh_result = torch.clip(real_image,eps,1-eps)*2.0-1.0
  return torch.arctanh(tanh_result)