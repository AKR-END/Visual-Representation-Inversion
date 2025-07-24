import clip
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

def get_many_text_features(model, tokenizer, texts):
  tokenized_text = tokenizer(texts).to("cuda")
  text_features = model.encode_text(tokenized_text)
  return text_features

def get_many_image_features(model, batch_of_images, vision_model):
  inputs = batch_of_images.to("cuda")
  # clip_image_features = model.encode_image(batch_of_images)
  # clip_image_features_normed = clip_image_features / clip_image_features.norm(dim=-1, keepdim=True)

  vision_model.eval()
  for p in vision_model.parameters():
    p.requires_grad_(False)
  vision_out = vision_model.vision_model(
      pixel_values        = inputs,
      output_hidden_states = True,   
      return_dict          = True,
      interpolate_pos_encoding = True
  )
  sequence = vision_out.hidden_states[-1]

  cls_token     = sequence[:, 0]        
  patch_tokens  = sequence[:, 1:]       
  
  cls_embedding = vision_model.visual_projection(cls_token)  
  cls_embedding = cls_embedding / cls_embedding.norm(dim=-1, keepdim=True)  

  # print(torch.nn.functional.cosine_similarity(cls_embedding, clip_image_features_normed).mean())
  # print(sequence.shape)
  image_features = sequence

  proj_layer = vision_model.visual_projection
  
  image_features = proj_layer(image_features)  
  image_features = image_features / image_features.norm(dim=-1, keepdim=True) 
  return image_features

def loss_between_images_and_text(
  model,
  vision_model,
  batch_of_images, #[batch, 3, 224, 224]
  text_features, #[number of texts, 512]
  target_values=None,
  alpha = 0.3
  ):

  text_features_normed = text_features / text_features.norm(dim=-1, keepdim=True) 
  image_features = get_many_image_features(model, batch_of_images, vision_model)
  
  text_features_normed = text_features_normed.expand(32,50,512)

  scores = F.cosine_similarity(image_features, text_features_normed, dim=-1)
  
  # mse_scores = ((image_features - text_features_normed) ** 2).mean(dim=-1)
  # attn_weights = get_attention_weights(vision_model, batch_of_images)
  # weighted_loss = (scores * attn_weights)
  # ssl = spatial_smoothing_loss(image_features[:,1:,:], (7,7))

  cls_score = scores[:,0]
  patch_score = scores[:,1:].mean(dim=-1)

  
  return alpha * cls_score.mean() + (1-alpha) * patch_score.mean()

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

def apply_color_augmentations(x, p_grayscale=0.1, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1):
  transform = transforms.Compose([
      transforms.RandomGrayscale(p=p_grayscale),
      transforms.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue),
  ])
  return transform(x)

def add_noise(x,scale=0.1):
  return x + (torch.rand_like(x))*scale

def make_image_augmentations(
    image_in,
    count = 1,
    clip = True,
    jitter_scale = 3,
    noise_scale = 0.1,
    colour_aug = False,
    ):

  images_collected = []

  for _ in range(count):
    image_resized_now = image_in
    image_resized_now = add_jitter(image_resized_now,size=jitter_scale) if jitter_scale is not None else add_jitter(image_resized_now,size=0)
    image_resized_now = add_noise(image_resized_now,scale=noise_scale) if noise_scale is not None else image_resized_now
    image_resized_now = apply_color_augmentations(image_resized_now) if colour_aug else image_resized_now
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
    if image_id is None:
      wandb.log({
        f"Resolution_{step}": res,
        f"Resolution_image_{step}": wandb.Image(data),
      })
    else:
      wandb.log({
        f"Resolution_{image_id}_{step}": res,
        f"Resolution_image_{image_id}_{step}": wandb.Image(data),
      })

def warp_image(I_pil: Image.Image, flow: torch.Tensor, device='cuda') -> torch.Tensor:
    to_tensor = transforms.ToTensor()
    I = to_tensor(I_pil).unsqueeze(0).to(device)  # [1, 3, H, W]
    flow = flow.unsqueeze(0).to(device)           # [1, 2, H, W]

    N, C, H, W = I.shape

    # Create mesh grid
    yy, xx = torch.meshgrid(
        torch.arange(H, device=I.device, dtype=I.dtype),
        torch.arange(W, device=I.device, dtype=I.dtype),
        indexing='ij'
    )
    grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)  # (1, H, W, 2)

    # Add flow to base grid
    flow = flow.permute(0, 2, 3, 1)  # (N, H, W, 2)
    grid = grid + flow  # (N, H, W, 2)

    # Normalize grid to [-1, 1]
    grid_x = 2.0 * grid[..., 0] / max(W - 1, 1) - 1.0
    grid_y = 2.0 * grid[..., 1] / max(H - 1, 1) - 1.0
    grid_norm = torch.stack((grid_x, grid_y), dim=-1)  # (N, H, W, 2)

    # Sample using grid_sample
    I_warped = F.grid_sample(I, grid_norm, mode='bilinear', padding_mode='border', align_corners=True)

    return I_warped

def log_of_resolution_images(all_image_perturbations,step=None,starting_flow_image=None,flow_index=5):
  for i, p in enumerate(all_image_perturbations):
    if i >= 8:
      if i == 8:
          data = warp_image(starting_flow_image,all_image_perturbations[i])
          print(data.shape)
          data = data.squeeze(0)
      else:   
          data = all_image_perturbations[i][0]
      res = data.shape[1]
      data = raw_to_real_image(data).detach().cpu().numpy().transpose([1,2,0])
      data = data - np.min(data)
      data = data / np.max(data)
      data = Image.fromarray((data*255).astype(np.uint8))
      data = data.resize((224, 224), resample=Image.NEAREST)
      data = np.array(data)
      wandb.log({
        f"Resolution_frame_2_{step}": res,
        f"Resolution_image_frame_2_{step}": wandb.Image(data),
      })
    else:
      data = all_image_perturbations[i][0]
      data = raw_to_real_image(data).detach().cpu().numpy().transpose([1,2,0])
      data = data - np.min(data)
      data = data / np.max(data)
      res = data.shape[0]
      data = Image.fromarray((data*255).astype(np.uint8))
      data = data.resize((224, 224), resample=Image.NEAREST)
      data = np.array(data)
      wandb.log({
        f"Resolution_frame_1_{step}": res,
        f"Resolution_image_frame_1_{step}": wandb.Image(data),
      })

def convert_to_image(data):
  data = raw_to_real_image(data).detach().cpu().numpy().transpose([1,2,0])
  data = data - np.min(data)
  data = data / np.max(data)
  data = Image.fromarray((data*255).astype(np.uint8))
  return data

def generate_image(
  models_and_tokenizers_to_use,
  target_texts_and_values,
  starting_image = None,
  original_resolution = 224,
  large_resolution = 224, # adding the buffer on the side
  resolutions = [1,3,7,14,28,56,112,224],
  batch_size = 32,
  lr = 2e-1,
  steps = 100,
  jitter_scale = 56, #x-y pixel jitter
  noise_scale = 0.2,
  colour_aug = False,
  augmentation_copies = 32, #how many augmentations to get a gradient from at once
  greyscale_only = False,
  gradient_sign_only = False, # to get only the gradient signs, needs 1e4 smaller LR or so
  attack_size_factor = None, #40/255 # for limiting the attack size
  step_to_show = 100, # how often to show the image during generation
  multiple_generations_at_once = 1,
  frame_1_guiding_images_tensor = None,
  frame_2_guiding_images_tensor = None,
  separate_image_weights = None,
  inpainting_mask = None,
  image_id = None,
  alpha = 0.3,
  checkpoints = [100,300,1000],
  flow_index = 5,
  ):


  target_texts = [x[1] for x in target_texts_and_values]
  target_values = [x[0] for x in target_texts_and_values]

  resolutions = list(sorted(list(set(resolutions)))) # just making sure no duplicates and sorted
  print(f"resolutions={resolutions}")

  # encoding the texts with the models
  text_features_list = [torch.Tensor(get_many_text_features(model,tokenizer,target_texts).detach()).to("cuda") for (model,tokenizer,_,_,_) in models_and_tokenizers_to_use]
  if frame_1_guiding_images_tensor is not None:
    frame_1_guiding_images_features_list = [torch.Tensor(get_many_image_features(model,normalize_fns_list[j](frame_1_guiding_images_tensor.to("cuda")), vision_model).detach()).to("cuda") for j,(model,tokenizer,vision_model,_,_) in enumerate(models_and_tokenizers_to_use)]
  if frame_2_guiding_images_tensor is not None:
    frame_2_guiding_images_features_list = [torch.Tensor(get_many_image_features(model,normalize_fns_list[j](frame_2_guiding_images_tensor.to("cuda")), vision_model).detach()).to("cuda") for j,(model,tokenizer,vision_model,_,_) in enumerate(models_and_tokenizers_to_use)]

  if separate_image_weights is None:
    target_values = target_values + ([1.0]*frame_1_guiding_images_tensor.shape[0])
    target_values = target_values + ([1.0]*frame_2_guiding_images_tensor.shape[0])
  else:
    target_values = target_values + separate_image_weights


  image_count = augmentation_copies
  batch_count = int(np.ceil(image_count/batch_size))


  if starting_image is None:
    # the image to start from
    np_image_now = np.ones((multiple_generations_at_once,3,large_resolution,large_resolution))*0.5
  else:
    np_image_now = np.concatenate([starting_image]*multiple_generations_at_once,axis=0)


  torch_image_raw = real_to_raw_image(torch.Tensor(np_image_now).to("cuda"))
  original_image = torch.Tensor(np_image_now).to("cuda")

  very_start_image = np.array(np_image_now)

  # getting all perturbations at all resolutions to train
  total_perturbation = 0.0
  all_image_perturbations = [
    torch.tensor(
        np.ones((multiple_generations_at_once, 3, res, res)) * 0.0,
        dtype=torch.float32,
        device="cuda",
        requires_grad=True
    )
    for res in resolutions
  ]
  flow_res = resolutions[flow_index]
  for i, res in enumerate(resolutions):
    if i == flow_index:
      all_image_perturbations.append(
        torch.tensor(
            np.ones((2, flow_res, flow_res)) * 0.0,
            dtype=torch.float32,
            device="cuda",
            requires_grad=True
        )
      )
    elif i > flow_index:
      all_image_perturbations.append(
        torch.tensor(
            np.ones((multiple_generations_at_once, 3, res, res)) * 0.0,
            dtype=torch.float32,
            device="cuda",
            requires_grad=True
        )
      )
    else:
      continue
  
  

  optimizer = SGD(all_image_perturbations,lr=lr)#, weight_decay=1e-5)

  # Scheduler setup -- just constant works well!
  scheduler = LambdaLR(optimizer, lambda step: 1.0)

  images_to_start_raw = torch_image_raw.to("cuda")


  collected_images = []

  tqdm_range = tqdm.tqdm(range(steps))

  for step in tqdm_range:

    frame_1_total_perturbation = 0.0
    frame_2_total_perturbation = 0.0
    for i,p in enumerate(all_image_perturbations):
      if i >= len(resolutions):
        if i == len(resolutions):
          flow_image = 0.0
          for i in range(flow_index+1):
            data = all_image_perturbations[i][0].unsqueeze(0)
            print(data.shape)
            upscaled_perturbation_now = F.interpolate(data, size=(flow_res, flow_res), mode='bicubic' if data.shape[1] > 1 else 'nearest')
            flow_image += upscaled_perturbation_now
          image = warp_image(convert_to_image(flow_image.squeeze(0)),p)
          upscaled_perturbation_now = F.interpolate(image, size=(large_resolution, large_resolution), mode='bicubic' if resolutions[i - len(resolutions)] > 1 else 'nearest')
        else:
          upscaled_perturbation_now = F.interpolate(p, size=(large_resolution, large_resolution), mode='bicubic' if resolutions[i - len(resolutions)] > 1 else 'nearest')
        frame_2_total_perturbation += upscaled_perturbation_now
      else:
        upscaled_perturbation_now = F.interpolate(p, size=(large_resolution, large_resolution), mode='bicubic' if resolutions[i] > 1 else 'nearest')
        frame_1_total_perturbation += upscaled_perturbation_now

    frame_1_image_perturbation_to_use = frame_1_total_perturbation
    frame_2_image_perturbation_to_use = frame_2_total_perturbation

    frame_1_collected_images = []
    frame_2_collected_images = []

    frame_1_collected_images.append(
        raw_to_real_image((images_to_start_raw + frame_1_image_perturbation_to_use)).detach().cpu().numpy()
      )
    frame_2_collected_images.append(
        raw_to_real_image((images_to_start_raw + frame_2_image_perturbation_to_use)).detach().cpu().numpy()
      )


    losses_split = []

    losses = []
    for it in range(batch_count):
      i1 = it*batch_size
      i2 = min([(it+1)*batch_size, image_count])

      for i_model,(model,tokenizer,vision_model,mean,std) in enumerate(models_and_tokenizers_to_use):

        model.eval()

        frame_1_image_to_augment = raw_to_real_image(images_to_start_raw + frame_1_image_perturbation_to_use)
        frame_2_image_to_augment = raw_to_real_image(images_to_start_raw + frame_2_image_perturbation_to_use)

        # if I want to recompute them for each step, fixed by default
        augmentation_copies_to_use = augmentation_copies
        jitter_scale_to_use = jitter_scale
        noise_scale_to_use = noise_scale
        colour_aug_to_use = colour_aug

        frame_1_image_variations = make_image_augmentations(
          frame_1_image_to_augment.to("cuda"),
          i2-i1,
          augmentation_copies_to_use,
          jitter_scale=jitter_scale_to_use,
          noise_scale=noise_scale_to_use,
          colour_aug=colour_aug_to_use,
        )
        frame_2_image_variations = make_image_augmentations(
          frame_2_image_to_augment.to("cuda"),
          i2-i1,
          augmentation_copies_to_use,
          jitter_scale=jitter_scale_to_use,
          noise_scale=noise_scale_to_use,
          colour_aug=colour_aug_to_use,
        )

        frame_1_loss = -1.0*loss_between_images_and_text(
            model,
            vision_model,
            normalize_fns_list[i_model](torch.clip(frame_1_image_variations[:i2-i1],0,1)),
            frame_1_guiding_images_features_list[i_model],
            target_values=target_values,
            alpha = alpha
        )

        frame_2_loss = -1.0*loss_between_images_and_text(
            model,
            vision_model,
            normalize_fns_list[i_model](torch.clip(frame_2_image_variations[:i2-i1],0,1)),
            frame_2_guiding_images_features_list[i_model],
            target_values=target_values,
            alpha = alpha
        )
        frame_1_loss = torch.mean(frame_1_loss)
        frame_2_loss = torch.mean(frame_2_loss)
        loss = frame_1_loss + frame_2_loss
        losses.append(loss.item())
        loss.backward(retain_graph=True)


    # getting just the gradient sign
    if gradient_sign_only:
      for i,p in enumerate(all_image_perturbations):
        p.grad.data.sign_()


    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()

    ell_infty = np.max(np.abs(frame_1_collected_images[-1][0]-frame_1_collected_images[0][0]))*255 + np.max(np.abs(frame_2_collected_images[-1][0]-frame_2_collected_images[0][0]))*255

    if step % step_to_show == 0:
      # if step in checkpoints:
      #   log_of_resolution_images(all_image_perturbations,step=step, starting_flow_image=convert_to_image(all_image_perturbations[flow_index][0]),flow_index=flow_index)
        
      #   wandb.log({
      #     "generation_step": step,
      #     "image_frame_1": wandb.Image(frame_1_collected_images[-1][0].transpose([1,2,0])),
      #     "image_frame_2": wandb.Image(frame_2_collected_images[-1][0].transpose([1,2,0])),
      #   })
      wandb.log({
        f"frame_1_loss": frame_1_loss,
        f"frame_2_loss": frame_2_loss,
        f"generation_step": step,
        "image_frame_1": wandb.Image(frame_1_collected_images[-1][0].transpose([1,2,0])),
        "image_frame_2": wandb.Image(frame_2_collected_images[-1][0].transpose([1,2,0])),
      })

      print(f"step={step} frame_1_loss={frame_1_loss} frame_2_loss={frame_2_loss} ell_infty={int(ell_infty*10)/10}/255")

  for i in range(flow_index+1):
    data = all_image_perturbations[i][0].unsqueeze(0)
    print(data.shape)
    upscaled_perturbation_now = F.interpolate(data, size=(flow_res, flow_res), mode='bicubic' if data.shape[1] > 1 else 'nearest')
    flow_image += upscaled_perturbation_now

  log_of_resolution_images(all_image_perturbations,step=steps, starting_flow_image=convert_to_image(flow_image.squeeze(0)),flow_index=flow_index)
  
  wandb.log({
    "generation_step": steps,
    f"image_frame_1": wandb.Image(frame_1_collected_images[-1][0].transpose([1,2,0])),
    f"image_frame_2": wandb.Image(frame_2_collected_images[-1][0].transpose([1,2,0])),
    f"Ground_truth_frame_1": wandb.Image(frame_1_guiding_images_tensor[0].permute([1,2,0]).numpy()),
    f"Ground_truth_frame_2": wandb.Image(frame_2_guiding_images_tensor[0].permute([1,2,0]).numpy()),
    f"alpha": alpha,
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

    image_path = [
      "../real_images/girl.png",
      "../real_images/bike.jpg",
      "../real_images/bus.jpg",
    ]
    video_frames = [
      "../video_frames/thumb_0002.png",
      "../video_frames/thumb_0003.png",
    ]

    loader = load_images(video_frames, batch_size=1)  

    it = iter(loader)
    batch = next(it)
    guiding_images_batch = batch
    frame_1_guiding_images_tensor = guiding_images_batch
    batch = next(it)
    guiding_images_batch = batch
    frame_2_guiding_images_tensor = guiding_images_batch

    collected_images = generate_image(
      models_and_tokenizers_to_use,
      target_texts_and_values = [],
      large_resolution = config.large_resolution,
      resolutions = config.resolutions,
      steps = config.steps,
      lr = config.lr,
      jitter_scale = config.jitter_scale,
      noise_scale = config.noise_scale,
      colour_aug = config.colour_aug,
      frame_1_guiding_images_tensor = frame_1_guiding_images_tensor,
      frame_2_guiding_images_tensor = frame_2_guiding_images_tensor,
      image_id = "frame1",
      alpha = config.alpha,
      checkpoints = config.checkpoints,
      step_to_show=config.step_to_show,
    ) 

if __name__ == "__main__":
    seed_everything(42)
    wandb.login()

    models_to_load = [("OpenAI-ViT-B/32",None)]
    models_and_tokenizers = load_models_and_tokenizers(models_to_load)

    chosen_model_ids = [0]
    models_and_tokenizers_to_use = [x for i,x in enumerate(models_and_tokenizers) if i in chosen_model_ids]
    normalize_fns_list = [lambda x: normalize_for_clip(x,mean,std) for (_,_,_,mean,std) in models_and_tokenizers_to_use]

    sweep_config = {
        "method": "grid",
        "metric": {
          "name": "loss_frame2",
          "goal": "minimize",
        },
        "name": "Simul",
        "parameters": {
          "optimizer": {"values": ["SGD"]},
          "lr": {"values": [2]},
          "large_resolution": {"values": [224]},
          "resolutions": {"values": [[1,3,7,14,28,56,112,224]]},
          "flow_index": {"values": [2,3,4,5]},
          "steps": {"values": [1500]},
          "jitter_scale": {"values": [0]},
          "noise_scale": {"values": [0.2]},
          "colour_aug": {"values": [False]},  
          "alpha": {"values": [0.4]},
          "checkpoints": {"values": [[100,300,1000]]},
          "step_to_show": {"values": [100]},
        }
    }
  
    sweep_id = wandb.sweep(sweep_config, project="OF_Test")
    wandb.agent(sweep_id, main)