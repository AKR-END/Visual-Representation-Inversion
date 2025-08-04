import clip
import os
from PIL import Image
import open_clip
import tqdm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from torch.optim import AdamW, Adam, SGD
import numpy as np
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from scipy import stats
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
import torch
import wandb
import cv2
import timm

torch.hub.set_dir("/scratch/akr")

def seed_everything(seed=0, harsh=False):
    """
    Seeds all important random functions
    Args:
        seed (int, optional): seed value. Defaults to 0.
        harsh (bool, optional): torch backend deterministic. Defaults to False.
    """
    # random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    if harsh:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

def load_models_and_tokenizers(models_to_load):
    models_and_tokenizers = []
    for model_str, data_str in models_to_load:

        print(f"Loading {model_str} on data {data_str}")

        if model_str.lower().startswith("dino_v1"):
            # Load DINOv1 via timm
            model = timm.create_model("dino_vitb16", pretrained=True)  # adjust variant if needed
            model.eval()
            model.to("cuda")

            # DINOv1 is vision-only; no tokenizer
            embedding_dim = model.embed_dim if hasattr(model, "embed_dim") else 768  # typically 768

            models_and_tokenizers.append((model, None, None, embedding_dim, None))

    return models_and_tokenizers


def raw_to_real_image(raw_image):
  return (torch.tanh(raw_image)+1.0)/2.0

def real_to_raw_image(real_image,eps=1e-5):
  tanh_result = torch.clip(real_image,eps,1-eps)*2.0-1.0
  return torch.arctanh(tanh_result)

def get_many_image_features(model, batch_of_images):
    inputs = batch_of_images.to("cuda")
    with torch.no_grad():
        # ViT-based DINO exposes forward_features; returns token sequence where first is CLS
        features = model.forward_features(inputs)  # [B, N_tokens, embed_dim]
        cls_token = features[:, 0]  # [B, embed_dim]
        cls_embedding = cls_token / cls_token.norm(dim=-1, keepdim=True)
    return cls_embedding  # [B, embed_dim]


def loss_between_images_and_text(
    model,
    batch_of_images, #[batch, 3, 224, 224]
    guiding_images_features, #[number of texts, 512]
    ):

    image_cls_embedding = get_many_image_features(model, batch_of_images)

    return F.cosine_similarity(image_cls_embedding, guiding_images_features, dim=-1)

  
def add_jitter(x,size=3,res=224):
  in_res = x.shape[2]
  if size > 0:
    x_shift = np.random.choice(range(-size,size+1))
    y_shift = np.random.choice(range(-size,size+1))
  elif size == 0:
    x_shift = 0
    y_shift = 0
  x = torch.roll(x,shifts=(x_shift, y_shift),dims=(-2,-1))
  x = x[:,:,(in_res-res)//2:(in_res-res)//2+res,(in_res-res)//2:(in_res-res)//2+res]
  return x

def add_noise(x,scale=0.1):
  return x + (torch.rand_like(x))*scale

def make_image_augmentations(
    image_in,
    count = 1,
    clip = True,
    jitter_scale = 3,
    noise_scale = 0.1,
    ):

  images_collected = []

  for _ in range(count):
    image_resized_now = image_in
    image_resized_now = add_jitter(image_resized_now,size=jitter_scale) if jitter_scale is not None else add_jitter(image_resized_now,size=0)
    image_resized_now = add_noise(image_resized_now,scale=noise_scale) if noise_scale is not None else image_resized_now
    images_collected.append(image_resized_now)

  return torch.clip((torch.concatenate(images_collected,axis=0)),0,1) if clip else (torch.concatenate(images_collected,axis=0))

def log_resolution_images(all_image_perturbations, image_id=None,step=None):
  for i, p in enumerate(all_image_perturbations):
    data = all_image_perturbations[i][0]
    data = raw_to_real_image(data).detach().cpu().numpy().transpose([1,2,0])
    data = data - np.min(data)
    data = data / np.max(data)
    res = data.shape[0]
    data = Image.fromarray((data*255).astype(np.uint8))
    data = data.resize((224, 224), resample=Image.NEAREST)
    data = np.array(data)
    
    wandb.log({
      f"Resolution": res,
      f"Perturbation_{image_id}_{step}": wandb.Image(data),
    })
  
def generate_image(
  models_and_tokenizers_to_use,
  starting_image = None,
  original_resolution = 224,
  large_resolution = 336, # adding the buffer on the side
  resolutions = [1,3,7,14,28,56,112,224],
  batch_size = 32,
  lr = 2e-1,
  steps = 100,
  jitter_scale = 56, #x-y pixel jitter
  noise_scale = 0.2,
  augmentation_copies = 32, #how many augmentations to get a gradient from at once
  gradient_sign_only = False, # to get only the gradient signs, needs 1e4 smaller LR or so
  step_to_show = 100, # how often to show the image during generation
  multiple_generations_at_once = 1,
  guiding_images_tensor = [torch.ones((1,3,224,224))],
  image_id = None,
  checkpoints = [100,300,1000,3000],
  ):

  print("lr: ",lr)
  print("large_resolution: ",large_resolution)
  print("steps: ",steps)
  print("jitter_scale: ",jitter_scale)
  print("noise_scale: ",noise_scale)
  print("augmentation_copies: ",augmentation_copies)

  global all_image_perturbations
  global collected_images


  resolutions = list(sorted(list(set(resolutions)))) # just making sure no duplicates and sorted
  print(f"resolutions={resolutions}")

  guiding_images_features_list = get_many_image_features(models_and_tokenizers_to_use[0][0],guiding_images_tensor)


  image_count = augmentation_copies
  batch_count = int(np.ceil(image_count/batch_size))


  np_image_now = np.ones((multiple_generations_at_once,3,large_resolution,large_resolution))*0.5


  torch_image_raw = real_to_raw_image(torch.Tensor(np_image_now).to("cuda"))
  original_image = torch.Tensor(np_image_now).to("cuda")

  very_start_image = np.array(np_image_now)

  # getting all perturbations at all resolutions to train
  total_perturbation = 0.0
  all_image_perturbations = [
    torch.tensor(
        0.0 * (np.random.rand(*(multiple_generations_at_once, 3, res, res)) * 2 - 1),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True
    )
        for res in resolutions
    ]

  optimizer = SGD(all_image_perturbations,lr=lr)#, weight_decay=1e-5)

  # Scheduler setup -- just constant works well!
  scheduler = LambdaLR(optimizer, lambda step: 1.0)

  images_to_start_raw = torch_image_raw.to("cuda")


  collected_images = []

  tqdm_range = tqdm.tqdm(range(steps))

  for step in tqdm_range:


    total_perturbation = 0.0
    for i,p in enumerate(all_image_perturbations):
      upscaled_perturbation_now = F.interpolate(p, size=(large_resolution, large_resolution), mode='bicubic' if resolutions[i] > 1 else 'nearest')
      total_perturbation += upscaled_perturbation_now

    image_perturbation_to_use = total_perturbation


    collected_images.append(
        raw_to_real_image((images_to_start_raw + image_perturbation_to_use)).detach().cpu().numpy()
    ) 

    losses_split = []

    losses = []
    for it in range(batch_count):
      i1 = it*batch_size
      i2 = min([(it+1)*batch_size, image_count])

      for i_model,(model,tokenizer,vision_model,mean,std) in enumerate(models_and_tokenizers_to_use):

        model.eval()

        image_to_augment = raw_to_real_image(images_to_start_raw + image_perturbation_to_use)

        # if I want to recompute them for each step, fixed by default
        augmentation_copies_to_use = augmentation_copies
        jitter_scale_to_use = jitter_scale
        noise_scale_to_use = noise_scale

        image_variations = make_image_augmentations(
          image_to_augment.to("cuda"),
          i2-i1,
          augmentation_copies_to_use,
          jitter_scale=jitter_scale_to_use,
          noise_scale=noise_scale_to_use,
        )
        # image_variations = image_to_augment.to("cuda")

        # print(f"target_values {target_values}")

        loss = -1.0*loss_between_images_and_text(
            model,
            torch.clip(image_variations[:i2-i1],0,1),
            guiding_images_features_list[i_model],
        )

        loss = torch.mean(loss)*multiple_generations_at_once
        losses.append(loss.item())
        loss.backward(retain_graph=True)


    # getting just the gradient sign
    if gradient_sign_only:
      for i,p in enumerate(all_image_perturbations):
        p.grad.data.sign_()


    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()

    ell_infty = np.max(np.abs(collected_images[-1][0]-collected_images[0][0]))*255

    if step % step_to_show == 0:
      # log_resolution_images(all_image_perturbations,image_id=image_id,step=step)
      wandb.log({
        f"generation_step": step,
        f"image_{image_id}": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
        f"loss_{image_id}": loss,
      })

      print(f"step={step} {losses} ell_infty={int(ell_infty*10)/10}/255")

  log_resolution_images(all_image_perturbations,image_id=image_id,step=steps)
  
  wandb.log({
    f"generation_step": step,
    f"image_{image_id}": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
    f"Ground_truth_{image_id}": wandb.Image(guiding_images_tensor[0].permute([1,2,0]).numpy()),
    f"loss_{image_id}": loss,
    # f"alpha": alpha,
  })
  return collected_images

class ImageDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = image_paths

        # Define the transformation pipeline
        self.transform = transforms.Compose([
            transforms.Resize(224),  # Resize shorter side to 224, maintain aspect ratio
            transforms.CenterCrop(224),  # Crop the center 224x224
            transforms.ToTensor(),  # Convert to tensor and normalize to [0,1]
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        tensor = self.transform(image)
        return tensor

def load_images(image_paths, batch_size=32):
    """
    Load images from list of paths and return batched tensor

    Args:
        image_paths (list): List of paths to image files
        batch_size (int): Size of batches to return

    Returns:
        DataLoader that yields tensors of shape [batch_size, 3, 224, 224]
    """
    dataset = ImageDataset(image_paths)
    dataloader = DataLoader(dataset,
                          batch_size=batch_size,
                          shuffle=False,
                          num_workers=4)
    return dataloader

def main(config=None):
  with wandb.init(config=config):
    config = wandb.config
    
    exp_img = [
      "../exp_img/bus.jpg",
      "../exp_img/dog.png",
      "../exp_img/elephant.png",
      "../exp_img/kite.png",
      "../exp_img/man.png",
      "../exp_img/owl.png",
      "../exp_img/pizza.png",
      "../exp_img/plane.png",
      "../exp_img/stop.png",
      "../exp_img/teddybear.png",
      "../exp_img/truck.png",
      "../exp_img/woman_dog.png",
    ]
    
    video_frames = [
        "../video_frames/thumb_0002.png",
        "../video_frames/thumb_0003.png",
    ]

    loader = load_images(exp_img, batch_size=1)
    name = ["bus","dog","elephant","kite","man","owl","pizza","plane","stop","teddybear","truck","woman_dog"]
    for i, batch in enumerate(loader):
      guiding_images_batch = batch

      collected_images = generate_image(
          models_and_tokenizers_to_use,
          lr = config.lr,
          large_resolution = config.large_resolution,
          resolutions = config.resolutions,
          steps = config.steps,
          jitter_scale = config.jitter_scale,
          noise_scale = config.noise_scale,
          guiding_images_tensor = guiding_images_batch,
          image_id = name[i],
          step_to_show = 100,
          augmentation_copies = config.augmentation_copies,
      ) 

if __name__ == "__main__":
    wandb.login()
    seed_everything(42)
    models_to_load = [("dino_vitb16",None)]
    models_and_tokenizers = load_models_and_tokenizers(models_to_load)

    chosen_model_ids = [0]
    models_and_tokenizers_to_use = [x for i,x in enumerate(models_and_tokenizers) if i in chosen_model_ids]

    resolutions = [i for i in range(1,337)]
    resolutions_244 = [i for i in range(1,245)]
    half_resolutions = [1,3,7,14,28,56,112,224]

    sweep_config = {
        "method": "grid",
        "metric": {
          "name": "loss",
          "goal": "minimize",
        },
        "name": "Higher_lr",
        "parameters": {
          "optimizer": {"values": ["SGD"]},
          "lr": {"values": [2,1,5e-1,3e-1,2e-1]},
          "large_resolution": {"values": [224]},
          "resolutions": {"values": [half_resolutions]},
          "steps": {"values": [1000]},
          "jitter_scale": {"values": [0]},
          "noise_scale": {"values": [0.2]},
          "augmentation_copies": {"values": [32]},
        }
    }

    sweep_id = wandb.sweep(sweep_config, project="Paper_experiments")
    wandb.agent(sweep_id, main)