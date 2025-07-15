import wandb
import numpy as np
from PIL import Image
from modules.clip_loader import raw_to_real_image


class logger:
    def time_step(self,step,loss):
        if image_id is None:
            wandb.log({
                f"loss": loss,
                f"epoch": step,
                f"Intermediate_image": wandb.Image(self.collected_images[-1][0].transpose([1,2,0]))
            })
        else:
            wandb.log({
                f"loss_{self.image_id}": loss,
                f"epoch_{self.image_id}": step,
                f"Intermediate_image_{self.image_id}": wandb.Image(self.collected_images[-1][0].transpose([1,2,0]))
            })

    def final_log(self):
        self.perturbations = []
        for i,p in enumerate(self.all_image_perturbations):
            data = self.all_image_perturbations[i][0]
            res = data.shape[1]
            data = raw_to_real_image(data).detach().cpu().numpy().transpose([1,2,0])
            data = data - np.min(data)
            data = data / np.max(data)
            data = Image.fromarray((data*255).astype(np.uint8))
            self.perturbations.append(data)
            data = data.resize((224, 224), resample=Image.NEAREST)
            data = np.array(data)
            if self.image_id is None:
                wandb.log({
                    "Resolution": res,
                    "Resolution_image": wandb.Image(data),
                })
            else:
                wandb.log({
                    f"Resolution_{self.image_id}": res,
                    f"Resolution_image_{self.image_id}": wandb.Image(data),
                })

        if self.image_id is None:
            wandb.log({
                f"Final_image": wandb.Image(self.collected_images[-1][0].transpose([1,2,0])),
                f"Ground_truth": wandb.Image(self.guiding_images_tensor[0].permute([1,2,0]).numpy()),
                f"alpha": self.alpha,
            })
        else:
            wandb.log({
                f"Final_image_{self.image_id}": wandb.Image(self.collected_images[-1][0].transpose([1,2,0])),
                f"Ground_truth_{self.image_id}": wandb.Image(self.guiding_images_tensor[0].permute([1,2,0]).numpy()),
                f"alpha_{self.image_id}": self.alpha,
            })