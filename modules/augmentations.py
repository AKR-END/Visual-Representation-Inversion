import torch
import numpy as np

class Augmentor:
    def __init__(self, augmentation_copies, jitter_scale, noise_scale):
        self.augmentation_copies = augmentation_copies
        self.jitter_scale = jitter_scale
        self.noise_scale = noise_scale

    def add_jitter(self,x):
        in_res = x.shape[2]
        if self.jitter_scale > 0:
            x_shift = np.random.choice(range(-self.jitter_scale,self.jitter_scale+1))
            y_shift = np.random.choice(range(-self.jitter_scale,self.jitter_scale+1))
        elif self.jitter_scale == 0:
            x_shift = 0
            y_shift = 0
        x = torch.roll(x,shifts=(x_shift, y_shift),dims=(-2,-1))
        x = x[:,:,(in_res-224)//2:(in_res-224)//2+224,(in_res-224)//2:(in_res-224)//2+224]
        return x

    def add_noise(self,x):
        return x + (torch.rand_like(x))*self.noise_scale
    
    def make_image_augmentations(
        self,
        image_in,
        clip = True,
        ):

        images_collected = []

        for _ in range(self.augmentation_copies):
            image_resized_now = image_in
            image_resized_now = self.add_jitter(image_resized_now) if self.jitter_scale is not None else self.add_jitter(image_resized_now)
            image_resized_now = self.add_noise(image_resized_now) if self.noise_scale is not None else image_resized_now
            images_collected.append(image_resized_now)

        return torch.clip((torch.concatenate(images_collected,axis=0)),0,1) if clip else (torch.concatenate(images_collected,axis=0))
