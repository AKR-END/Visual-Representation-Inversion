import torch
import numpy as np
import torchvision.transforms as transforms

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