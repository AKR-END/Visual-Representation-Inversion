import torch
import torch.nn.functional as F
import numpy as np
import tqdm
from PIL import Image
import wandb
from modules.clip_loader import get_many_text_features, get_many_image_features
from modules.augmentor import make_image_augmentations
from modules.loss import loss_between_images_and_text
from modules.flow import warp_image
from modules.real_to_raw_image import real_to_raw_image
from modules.raw_to_real_image import raw_to_real_image
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR


class Generator:
    def __init__(
        self, 
        models_and_tokenizers_to_use, 
        normalize_fns_list,
        starting_image = None,
        large_resolution = 224, 
        resolutions = [1,3,7,14,28,56,112,224], 
        batch_size = 32, 
        lr = 2e-1, 
        steps = 100, 
        jitter_scale = 56, 
        noise_scale = 0.2, 
        colour_aug = False, 
        augmentation_copies = 32, 
        gradient_sign_only = False, 
        step_to_show = 10, 
        guiding_images_tensor = None, 
        image_id = None, 
        alpha = 0.3,
        logger = None,
    ):
        self.models_and_tokenizers_to_use = models_and_tokenizers_to_use
        self.normalize_fns_list = normalize_fns_list
        self.starting_image = starting_image
        self.large_resolution = large_resolution
        self.resolutions = resolutions
        self.batch_size = batch_size
        self.lr = lr
        self.steps = steps
        self.jitter_scale = jitter_scale
        self.noise_scale = noise_scale
        self.colour_aug = colour_aug
        self.augmentation_copies = augmentation_copies
        self.gradient_sign_only = gradient_sign_only
        self.step_to_show = step_to_show
        self.image_id = image_id
        self.alpha = alpha
        self.guiding_images_tensor = guiding_images_tensor
        self.logger = logger
    
    def _init_perturbations(self):
        self.all_image_perturbations = [
        torch.tensor(
            0.0 * (np.random.rand(*(1, 3, res, res)) * 2 - 1),
            dtype=torch.float32,
            device="cuda",
            requires_grad=True
        )
            for res in self.resolutions
        ]
    
        self.optimizer = SGD(self.all_image_perturbations,lr=self.lr)#, weight_decay=1e-5)
        self.scheduler = LambdaLR(self.optimizer, lambda step: 1.0)


    
    def generate_image(self):
        self.resolutions = list(sorted(list(set(self.resolutions))))
        print(f"resolutions={self.resolutions}")

        self._init_perturbations()
        self.collected_images = []

        

        guiding_images_features_list = [torch.Tensor(get_many_image_features(model,normalize_fns_list[j](guiding_images_tensor.to("cuda")), vision_model).detach()).to("cuda") for j,(model,tokenizer,vision_model,_,_) in enumerate(models_and_tokenizers_to_use)]

        image_count = augmentation_copies
        batch_count = int(np.ceil(image_count/batch_size))

        if starting_image is None:
            np_image_now = np.ones((1,3,large_resolution,large_resolution))*0.5
        else:
            np_image_now = np.concatenate([starting_image]*1,axis=0)

        torch_image_raw = real_to_raw_image(torch.Tensor(np_image_now).to("cuda"))

        images_to_start_raw = torch_image_raw.to("cuda")


        tqdm_range = tqdm.tqdm(range(self.steps))
        for step in tqdm_range:


            total_perturbation = 0.0
            for i,p in enumerate(self.all_image_perturbations):
                upscaled_perturbation_now = F.interpolate(p, size=(self.large_resolution, self.large_resolution), mode='bicubic' if self.resolutions[i] > 1 else 'nearest')
                total_perturbation += upscaled_perturbation_now

            image_perturbation_to_use = total_perturbation

            self.collected_images.append(
                raw_to_real_image((images_to_start_raw + image_perturbation_to_use)).detach().cpu().numpy()
            )

            losses = []
            for it in range(batch_count):
                i1 = it*self.batch_size
                i2 = min([(it+1)*self.batch_size, self.image_count])

                for i_model,(model,_,vision_model,_,_) in enumerate(self.models_and_tokenizers_to_use):

                    model.eval()

                    image_to_augment = raw_to_real_image(images_to_start_raw + image_perturbation_to_use)

                    augmentation_copies_to_use = self.augmentation_copies

                    image_variations = make_image_augmentations(
                        image_to_augment.to("cuda"),
                        i2-i1,
                        augmentation_copies_to_use,
                        jitter_scale=self.jitter_scale,
                        noise_scale=self.noise_scale,
                        colour_aug=self.colour_aug,
                    )

                    loss = -1.0*loss_between_images_and_text(
                        model,
                        vision_model,
                        self.normalize_fns_list[i_model](torch.clip(image_variations[:i2-i1],0,1)),
                        guiding_images_features_list[i_model],
                        alpha = self.alpha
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
                self.logger.time_step(self,step,losses)
                print(f"step={step} {losses} ell_infty={int(ell_infty*10)/10}/255")

        self.logger.final_log(self)

def generate_image_using_optical_flow(
    models_and_tokenizers_to_use,
    starting_image = None,
    starting_flow_image = None,
    large_resolution = 224,
    resolutions = [1,3,7,14,28,56,112,224],
    flow_index = 6,
    batch_size = 32,
    lr = 2e-1,
    steps = 100,
    jitter_scale = 56, #x-y pixel jitter
    noise_scale = 0.2,
    colour_aug = False,
    augmentation_copies = 32,
    gradient_sign_only = False,
    step_to_show = 10,
    guiding_images_tensor = None,
    image_id = None,
    alpha = 0.3,
):

    global all_image_perturbations
    global collected_images

    resolutions = list(sorted(list(set(resolutions))))
    print(f"resolutions={resolutions}")
    flow_res = resolutions[flow_index]
    print(f"flow_res={flow_res}")

    guiding_images_features_list = [torch.Tensor(get_many_image_features(model,normalize_fns_list[j](guiding_images_tensor.to("cuda")), vision_model).detach()).to("cuda") for j,(model,tokenizer,vision_model,_,_) in enumerate(models_and_tokenizers_to_use)]

    image_count = augmentation_copies
    batch_count = int(np.ceil(image_count/batch_size))


    if starting_image is None:
        np_image_now = np.ones((1,3,large_resolution,large_resolution))*0.5
    else:
        np_image_now = np.concatenate([starting_image]*1,axis=0)


    torch_image_raw = real_to_raw_image(torch.Tensor(np_image_now).to("cuda"))
    original_image = torch.Tensor(np_image_now).to("cuda")

    total_perturbation = 0.0
    all_image_perturbations = []
    for res in resolutions:
        if res == flow_res:
            all_image_perturbations.append(
                torch.tensor(
                    0.0 * (np.random.rand(*(2, res, res)) * 2 - 1),
                    dtype=torch.float32,
                    device="cuda",
                    requires_grad=True
                )
            )
        else: 
            all_image_perturbations.append(
                torch.tensor(
                    0.0 * (np.random.rand(*(1, 3, res, res)) * 2 - 1),
                    dtype=torch.float32,
                    device="cuda",
                    requires_grad=True
                )
            )

    optimizer = SGD(all_image_perturbations,lr=lr)#, weight_decay=1e-5)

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

        collected_images.append(
            raw_to_real_image((images_to_start_raw + image_perturbation_to_use)).detach().cpu().numpy()
        )


        losses_split = []

        losses = []
        for it in range(batch_count):
            i1 = it*batch_size
            i2 = min([(it+1)*batch_size, image_count])

            for i_model,(model,_,vision_model,_,_) in enumerate(models_and_tokenizers_to_use):

            model.eval()

            image_to_augment = raw_to_real_image(images_to_start_raw + image_perturbation_to_use)
            

            # if I want to recompute them for each step, fixed by default
            augmentation_copies_to_use = augmentation_copies

            image_variations = make_image_augmentations(
                image_to_augment.to("cuda"),
                i2-i1,
                augmentation_copies_to_use,
                jitter_scale=jitter_scale,
                noise_scale=noise_scale,
                colour_aug=colour_aug
            )

            loss = -1.0*loss_between_images_and_text(
                model,
                vision_model,
                normalize_fns_list[i_model](torch.clip(image_variations[:i2-i1],0,1)),
                guiding_images_features_list[i_model],
                alpha = alpha
            )

            loss = torch.mean(loss)*1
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
            if image_id is None:
                wandb.log({
                    f"loss": loss,
                    f"epoch": step,
                    f"Intermediate_image": wandb.Image(collected_images[-1][0].transpose([1,2,0]))
                })
            else:
                wandb.log({
                    f"loss_{image_id}": loss,
                    f"epoch_{image_id}": step,
                    f"Intermediate_image_{image_id}": wandb.Image(collected_images[-1][0].transpose([1,2,0]))
                })

            print(f"step={step} {losses} ell_infty={int(ell_infty*10)/10}/255")

        perturbation_images = []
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
            "Resolution": res,
            "Resolution_image": wandb.Image(data),
            })
        else:
            wandb.log({
            f"Resolution_{image_id}": res,
            f"Resolution_image_{image_id}": wandb.Image(data),
            })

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