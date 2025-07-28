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

from perturbations import Perturbations
from augmentations import Augmentor

def seed_everything(seed=0, harsh=False):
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
        _, preprocess = clip.load(model_str.split("OpenAI-")[1], download_root="/scratch/akr")
        vision_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir="/scratch/akr").to("cuda")

        print(f"Loaded {model_str} {preprocess}")

        mean = preprocess.transforms[-1].mean
        std = preprocess.transforms[-1].std

        models_and_tokenizers.append((vision_model, mean, std))
    return models_and_tokenizers

def normalize_for_clip(x, mean, std):
    return (x - torch.Tensor(mean).reshape([1,3,1,1]).to("cuda")) / torch.Tensor(std).reshape([1,3,1,1]).to("cuda")

def raw_to_real_image(raw_image):
    return (torch.tanh(raw_image)+1.0)/2.0

def real_to_raw_image(real_image,eps=1e-5):
    tanh_result = torch.clip(real_image,eps,1-eps)*2.0-1.0
    return torch.arctanh(tanh_result)

def get_many_text_features(model, tokenizer, texts):
    tokenized_text = tokenizer(texts).to("cuda")
    text_features = model.encode_text(tokenized_text)
    return text_features

def get_many_image_features(batch_of_images, vision_model):
    inputs = batch_of_images.to("cuda")

    vision_out = vision_model.vision_model(
        pixel_values        = inputs,
        output_hidden_states = True,   
        return_dict          = True,
        interpolate_pos_encoding = True
    )
    sequence = vision_out.hidden_states[-1]

    cls_token     = sequence[:, 0]        
    patch_tokens  = sequence[:, 1:]       
    image_features = sequence

    proj_layer = vision_model.visual_projection

    image_features = proj_layer(image_features)  
    image_features = image_features / image_features.norm(dim=-1, keepdim=True) 
    return image_features

def loss_between_images_and_text(
    vision_model,
    batch_of_images,
    guiding_images_features,
    alpha = 0.3
    ):

    image_features = get_many_image_features(batch_of_images, vision_model)
    guiding_images_features = guiding_images_features.expand(32,50,512)

    scores = F.cosine_similarity(image_features, guiding_images_features, dim=-1)

    cls_score = scores[:,0]
    patch_score = scores[:,1:].mean(dim=-1)

    return alpha * cls_score.mean() + (1-alpha) * patch_score.mean()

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
    guiding_images_tensor = None,
    image_id = None,
    alpha = 0.3,
    checkpoints = [100,300,1000,3000],
    ):

    aug = Augmentor(augmentation_copies, jitter_scale, noise_scale)
    pert = Perturbations(resolutions)
    global all_image_perturbations
    global collected_images

    resolutions = list(sorted(list(set(resolutions)))) # just making sure no duplicates and sorted
    print(f"resolutions={resolutions}")

  
    guiding_images_features_list = [torch.Tensor(get_many_image_features(normalize_fns_list[j](guiding_images_tensor.to("cuda")), vision_model).detach()).to("cuda") for j,(vision_model,_,_) in enumerate(models_and_tokenizers_to_use)]



    image_count = augmentation_copies
    batch_count = int(np.ceil(image_count/batch_size))


    if starting_image is None:
    # the image to start from
        np_image_now = np.ones((1,3,large_resolution,large_resolution))*0.5
    else:
        np_image_now = np.concatenate([starting_image],axis=0)


    torch_image_raw = real_to_raw_image(torch.Tensor(np_image_now).to("cuda"))
    original_image = torch.Tensor(np_image_now).to("cuda")

    very_start_image = np.array(np_image_now)

    # getting all perturbations at all resolutions to train
    
    all_image_perturbations = pert.generate_perturbations()

    optimizer = SGD(all_image_perturbations,lr=lr)#, weight_decay=1e-5)

    # Scheduler setup -- just constant works well!
    scheduler = LambdaLR(optimizer, lambda step: 1.0)

    images_to_start_raw = torch_image_raw.to("cuda")


    collected_images = []

    tqdm_range = tqdm.tqdm(range(steps))

    for step in tqdm_range:

        image_perturbation_to_use = pert.compute_total_perturbation(all_image_perturbations, large_resolution)


        collected_images.append(raw_to_real_image((images_to_start_raw + image_perturbation_to_use)).detach().cpu().numpy())



        losses = []
        for it in range(batch_count):
            i1 = it*batch_size
            i2 = min([(it+1)*batch_size, image_count])

            for i_model,(vision_model,_,_) in enumerate(models_and_tokenizers_to_use):

                vision_model.eval()
                for p in vision_model.parameters():
                    p.requires_grad_(False)

                image_to_augment = raw_to_real_image(images_to_start_raw + image_perturbation_to_use)

                image_variations = aug.make_image_augmentations(image_to_augment.to("cuda"))

                loss = -1.0*loss_between_images_and_text(
                    vision_model,
                    normalize_fns_list[i_model](torch.clip(image_variations[:i2-i1],0,1)),
                    guiding_images_features_list[i_model],
                    alpha = alpha
                )

                loss = torch.mean(loss)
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
          alpha = config.alpha,
          step_to_show = 100,
          augmentation_copies = config.augmentation_copies,
      ) 

if __name__ == "__main__":
    wandb.login()
    seed_everything(42)
    models_to_load = [("OpenAI-ViT-B/32",None)]
    models_and_tokenizers = load_models_and_tokenizers(models_to_load)

    chosen_model_ids = [0]
    models_and_tokenizers_to_use = [x for i,x in enumerate(models_and_tokenizers) if i in chosen_model_ids]
    normalize_fns_list = [lambda x: normalize_for_clip(x,mean,std) for (_,mean,std) in models_and_tokenizers_to_use]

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
          "lr": {"values": [3,2,1]},
          "large_resolution": {"values": [224]},
          "resolutions": {"values": [half_resolutions]},
          "steps": {"values": [3000]},
          "jitter_scale": {"values": [0]},
          "noise_scale": {"values": [0.2]},
          "augmentation_copies": {"values": [32]},
          "alpha": {"values": [0.4]},
        }
    }

    sweep_id = wandb.sweep(sweep_config, project="rand")
    wandb.agent(sweep_id, main)