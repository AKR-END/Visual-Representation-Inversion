# logger.py
import numpy as np
from PIL import Image
import wandb

class WAndBLogger:
    def __init__(self):
        pass
    
    @staticmethod
    def log_resolution_images(perts, image_id, step):
        for p in perts:
            arr = ((np.tanh(p.detach().cpu().numpy()[0].transpose(1,2,0)) + 1)/2)
            arr = (arr - arr.min()) / (arr.max()-arr.min())
            img = Image.fromarray((arr*255).astype(np.uint8)).resize((224,224), Image.NEAREST)
            wandb.log({f"perturb_{image_id}_{step}_{p.shape[-1]}": wandb.Image(np.array(img))})
    
    @staticmethod
    def log_step(collected_images,step,loss,image_id = None):
        wandb.log({
        f"generation_step": step,
        f"image_{image_id}": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
        f"loss_{image_id}": loss,
      })

    @staticmethod
    def log_final(collected_images, guiding_images_tensor,loss, steps, image_id = None):
        wandb.log({
            f"generation_step": steps,
            f"image_{image_id}": wandb.Image(collected_images[-1][0].transpose([1,2,0])),
            f"Ground_truth_{image_id}": wandb.Image(guiding_images_tensor[0].permute([1,2,0]).numpy()),
            f"loss_{image_id}": loss
        })
