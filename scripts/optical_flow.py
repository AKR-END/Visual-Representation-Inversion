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
  guiding_images_tensor = None,
  separate_image_weights = None,
  inpainting_mask = None,
  image_id = None,
  alpha = 0.3,
  prev_resolutions = [],
  checkpoints = [100,300,1000,3000],
  ):

  global all_image_perturbations
  global collected_images

  target_texts = [x[1] for x in target_texts_and_values]
  target_values = [x[0] for x in target_texts_and_values]

  resolutions = list(sorted(list(set(resolutions)))) # just making sure no duplicates and sorted
  print(f"resolutions={resolutions}")

  # encoding the texts with the models
  text_features_list = [torch.Tensor(get_many_text_features(model,tokenizer,target_texts).detach()).to("cuda") for (model,tokenizer,_,_,_) in models_and_tokenizers_to_use]
  if guiding_images_tensor is not None:
    guiding_images_features_list = [torch.Tensor(get_many_image_features(model,normalize_fns_list[j](guiding_images_tensor.to("cuda")), vision_model).detach()).to("cuda") for j,(model,tokenizer,vision_model,_,_) in enumerate(models_and_tokenizers_to_use)]

    # adding them to the text_features_list
    # text_features_list = [torch.concatenate([text_features_list[i],guiding_images_features_list[i]],axis=0) for i in range(len(text_features_list))]
    text_features_list = guiding_images_features_list

    if separate_image_weights is None:
      target_values = target_values + ([1.0]*guiding_images_tensor.shape[0])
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

    if greyscale_only:
      image_perturbation_to_use = torch.mean(image_perturbation_to_use,axis=1,keepdims=True)

    # Register gradient hook to mask gradients during backward pass
    def hook_fn(grad):
        if inpainting_mask is not None:
            return grad * inpainting_mask
        return grad

    if inpainting_mask is not None:
        image_perturbation_to_use.register_hook(hook_fn)

    if attack_size_factor is None:
      collected_images.append(
        raw_to_real_image((images_to_start_raw + image_perturbation_to_use)).detach().cpu().numpy()
      )
    else:
      collected_images.append(
        np.clip((original_image + attack_size_factor*(raw_to_real_image(images_to_start_raw + image_perturbation_to_use) - original_image)).detach().cpu().numpy(),0,1)
      )


    losses_split = []

    losses = []
    for it in range(batch_count):
      i1 = it*batch_size
      i2 = min([(it+1)*batch_size, image_count])

      for i_model,(model,tokenizer,vision_model,mean,std) in enumerate(models_and_tokenizers_to_use):

        model.eval()

        if attack_size_factor is None:
          image_to_augment = raw_to_real_image(images_to_start_raw + image_perturbation_to_use)
        else:
          image_to_augment = original_image.to("cuda") + attack_size_factor*(raw_to_real_image(images_to_start_raw + image_perturbation_to_use) - original_image.to("cuda"))

        # if I want to recompute them for each step, fixed by default
        augmentation_copies_to_use = augmentation_copies
        jitter_scale_to_use = jitter_scale
        noise_scale_to_use = noise_scale
        colour_aug_to_use = colour_aug

        image_variations = make_image_augmentations(
          image_to_augment.to("cuda"),
          i2-i1,
          augmentation_copies_to_use,
          jitter_scale=jitter_scale_to_use,
          noise_scale=noise_scale_to_use,
          colour_aug=colour_aug_to_use,
        )
        # image_variations = image_to_augment.to("cuda")

        # print(f"target_values {target_values}")

        loss = -1.0*loss_between_images_and_text(
            model,
            vision_model,
            normalize_fns_list[i_model](torch.clip(image_variations[:i2-i1],0,1)),
            text_features_list[i_model],
            target_values=target_values,
            alpha = alpha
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
      if step in checkpoints:
        log_resolution_images(all_image_perturbations,image_id=image_id,step=step)
        wandb.log({
          f"image_{image_id}": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
        })
      if image_id is None:
        wandb.log({
          f"loss": loss,
          f"epoch": step
        })
      else:
         wandb.log({
          f"loss_{image_id}": loss,
          f"epoch_{image_id}": step
        })

      print(f"step={step} {losses} ell_infty={int(ell_infty*10)/10}/255")

  log_resolution_images(all_image_perturbations,image_id=image_id,step=step)
  for i, p in enumerate(all_image_perturbations):
    data = all_image_perturbations[i][0]
    data = raw_to_real_image(data).detach().cpu().numpy().transpose([1,2,0])
    data = data - np.min(data)
    data = data / np.max(data)
    res = data.shape[0]
    data = Image.fromarray((data*255).astype(np.uint8))
    prev_resolutions.append(data)
  
  if image_id is None:
    wandb.log({
      f"Final_image": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
      f"Ground_truth": wandb.Image(guiding_images_tensor[0].permute([1,2,0]).numpy()),
      f"alpha": alpha,
    })
  else:
    wandb.log({
      f"Final_image_{image_id}": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
      f"Ground_truth_{image_id}": wandb.Image(guiding_images_tensor[0].permute([1,2,0]).numpy()),
      f"alpha_{image_id}": alpha,
    })
  return collected_images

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

def log_of_resolution_images(all_image_perturbations,image_id=None,step=None,starting_flow_image=None):
  for i, p in enumerate(all_image_perturbations):
    if i == len(all_image_perturbations) - 1:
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
    
def generate_image_using_optical_flow(
  models_and_tokenizers_to_use,
  target_texts_and_values,
  starting_image = None,
  starting_flow_image = None,
  original_resolution = 224,
  large_resolution = 224, # adding the buffer on the side
  resolutions = [1,3,7,14,28,56,112,224],
  flow_index = 6,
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
  step_to_show = 10, # how often to show the image during generation
  multiple_generations_at_once = 1,
  guiding_images_tensor = None,
  separate_image_weights = None,
  inpainting_mask = None,
  image_id = None,
  alpha = 0.3,
  checkpoints = [100,300,1000,3000],
  ):

  global all_image_perturbations
  global collected_images

  target_texts = [x[1] for x in target_texts_and_values]
  target_values = [x[0] for x in target_texts_and_values]

  resolutions = list(sorted(list(set(resolutions))))
  flow_res = resolutions[flow_index]
  resolutions = [r for r in resolutions if r != flow_res]
  print(f"resolutions={resolutions}")

  # encoding the texts with the models
  text_features_list = [torch.Tensor(get_many_text_features(model,tokenizer,target_texts).detach()).to("cuda") for (model,tokenizer,_,_,_) in models_and_tokenizers_to_use]
  if guiding_images_tensor is not None:
    guiding_images_features_list = [torch.Tensor(get_many_image_features(model,normalize_fns_list[j](guiding_images_tensor.to("cuda")), vision_model).detach()).to("cuda") for j,(model,tokenizer,vision_model,_,_) in enumerate(models_and_tokenizers_to_use)]

    # adding them to the text_features_list
    # text_features_list = [torch.concatenate([text_features_list[i],guiding_images_features_list[i]],axis=0) for i in range(len(text_features_list))]
    text_features_list = guiding_images_features_list

    if separate_image_weights is None:
      target_values = target_values + ([1.0]*guiding_images_tensor.shape[0])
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
        0.0 * (np.random.rand(*(multiple_generations_at_once, 3, res, res)) * 2 - 1),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True
    )
        for res in resolutions
    ]

  if starting_flow_image is not None:
    all_image_perturbations.append(
      torch.tensor(
          0.0 * (np.random.rand(*(2, flow_res, flow_res)) * 2 - 1),
          dtype=torch.float32,
          device="cuda",
          requires_grad=True
        )
    )

  resolutions.append(flow_res)

  optimizer = SGD(all_image_perturbations,lr=lr)#, weight_decay=1e-5)

  # Scheduler setup -- just constant works well!
  scheduler = LambdaLR(optimizer, lambda step: 1.0)

  images_to_start_raw = torch_image_raw.to("cuda")


  collected_images = []

  tqdm_range = tqdm.tqdm(range(steps))

  for step in tqdm_range:


    total_perturbation = 0.0
    for i,p in enumerate(all_image_perturbations):
        if i == len(all_image_perturbations) - 1:
            image = warp_image(starting_flow_image,p)
            upscaled_perturbation_now = F.interpolate(image, size=(large_resolution, large_resolution), mode='bicubic' if resolutions[i] > 1 else 'nearest')
        else:
            upscaled_perturbation_now = F.interpolate(p, size=(large_resolution, large_resolution), mode='bicubic' if resolutions[i] > 1 else 'nearest')
    
        total_perturbation += upscaled_perturbation_now

    image_perturbation_to_use = total_perturbation

    if greyscale_only:
      image_perturbation_to_use = torch.mean(image_perturbation_to_use,axis=1,keepdims=True)

    # Register gradient hook to mask gradients during backward pass
    def hook_fn(grad):
        if inpainting_mask is not None:
            return grad * inpainting_mask
        return grad

    if inpainting_mask is not None:
        image_perturbation_to_use.register_hook(hook_fn)

    if attack_size_factor is None:
      collected_images.append(
        raw_to_real_image((images_to_start_raw + image_perturbation_to_use)).detach().cpu().numpy()
      )
    else:
      collected_images.append(
        np.clip((original_image + attack_size_factor*(raw_to_real_image(images_to_start_raw + image_perturbation_to_use) - original_image)).detach().cpu().numpy(),0,1)
      )


    losses_split = []

    losses = []
    for it in range(batch_count):
      i1 = it*batch_size
      i2 = min([(it+1)*batch_size, image_count])

      for i_model,(model,tokenizer,vision_model,mean,std) in enumerate(models_and_tokenizers_to_use):

        model.eval()

        if attack_size_factor is None:
          image_to_augment = raw_to_real_image(images_to_start_raw + image_perturbation_to_use)
        else:
          image_to_augment = original_image.to("cuda") + attack_size_factor*(raw_to_real_image(images_to_start_raw + image_perturbation_to_use) - original_image.to("cuda"))

        # if I want to recompute them for each step, fixed by default
        augmentation_copies_to_use = augmentation_copies
        jitter_scale_to_use = jitter_scale
        noise_scale_to_use = noise_scale
        colour_aug_to_use = colour_aug

        image_variations = make_image_augmentations(
          image_to_augment.to("cuda"),
          i2-i1,
          augmentation_copies_to_use,
          jitter_scale=jitter_scale_to_use,
          noise_scale=noise_scale_to_use,
          colour_aug=colour_aug_to_use,
        )
        # image_variations = image_to_augment.to("cuda")

        # print(f"target_values {target_values}")

        loss = -1.0*loss_between_images_and_text(
            model,
            vision_model,
            normalize_fns_list[i_model](torch.clip(image_variations[:i2-i1],0,1)),
            text_features_list[i_model],
            target_values=target_values,
            alpha = alpha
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
      if step in checkpoints:
        log_of_resolution_images(all_image_perturbations,image_id=image_id,step=step,starting_flow_image=starting_flow_image)
        wandb.log({
          f"image_{image_id}": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
        })
      if image_id is None:
        wandb.log({
          f"loss": loss,
          f"epoch": step
        })
      else:
         wandb.log({
          f"loss_{image_id}": loss,
          f"epoch_{image_id}": step,
        })

      print(f"step={step} {losses} ell_infty={int(ell_infty*10)/10}/255")

  log_of_resolution_images(all_image_perturbations,image_id=image_id,step=step,starting_flow_image=starting_flow_image)

  if image_id is None:
    wandb.log({
      f"Final_image": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
      f"Ground_truth": wandb.Image(guiding_images_tensor[0].permute([1,2,0]).numpy()),
      f"alpha": alpha,
    })
  else:
    wandb.log({
      f"Final_image_{image_id}": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
      f"Ground_truth_{image_id}": wandb.Image(guiding_images_tensor[0].permute([1,2,0]).numpy()),
      f"alpha_{image_id}": alpha,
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

    prev_resolutions = []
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
      guiding_images_tensor = guiding_images_batch,
      image_id = "frame1",
      alpha = config.alpha,
      prev_resolutions = prev_resolutions,
      checkpoints = config.checkpoints,
    ) 

    batch = next(it)
    guiding_images_batch = batch

    collected_images = generate_image_using_optical_flow(
      models_and_tokenizers_to_use,
      target_texts_and_values = [],
      starting_flow_image = prev_resolutions[config.flow_index],
      flow_index = config.flow_index,
      large_resolution = config.large_resolution,
      resolutions = config.resolutions,
      steps = config.steps,
      lr = config.lr,
      jitter_scale = config.jitter_scale,
      noise_scale = config.noise_scale,
      colour_aug = config.colour_aug,
      guiding_images_tensor = guiding_images_batch,
      image_id = "frame2",
      alpha = config.alpha,
      checkpoints = config.checkpoints,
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
        "parameters": {
          "optimizer": {"values": ["SGD"]},
          "lr": {"values": [1,5e-1,3e-1,2e-1]},
          "large_resolution": {"values": [224]},
          "resolutions": {"values": [[1,3,7,14,28,56,112,224]]},
          "flow_index": {"values": [3]},
          "steps": {"values": [3000]},
          "jitter_scale": {"values": [0]},
          "noise_scale": {"values": [0.2]},
          "colour_aug": {"values": [False]},  
          "alpha": {"values": [0.4]},
          "checkpoints": {"values": [[100,300,1000]]},
        }
    }

    sweep_id = wandb.sweep(sweep_config, project="Optical_flow_test")
    wandb.agent(sweep_id, main)