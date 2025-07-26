# generate.py
import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
import tqdm
import numpy as np
from embeddings    import Embedder
from losses        import Loss
from augmentations import Augmentor
from perturbations import PerturbationManager
from logger        import WAndBLogger

class ImageGenerator:
    def __init__(self, models, config):
        """
        models: list of tuples from ModelLoader.load()
        config: wandb.config or simple Namespace
        """
        self.models = models
        self.cfg    = config # large_resolution, resolutions, batch_size, lr, steps, jitter_scale, noise_scale, augmentation_copies, step_to_show, alpha, image_id
        self.device = config.device
        self.loss_fn= Loss(alpha=config.alpha)
        self.logr   = WAndBLogger()
        self.aug    = Augmentor(config.jitter_scale, config.noise_scale)
        self.pm     = PerturbationManager(config.resolutions,
                                          gens=config.augmentation_copies,
                                          device=self.device)
        self.perts  = self.pm.init()
        self.opt    = SGD(self.perts, lr=config.lr)
        self.sch    = LambdaLR(self.opt, lambda s: 1.0)
        self.normalize_fns_list = [lambda x: Embedder.normalize(x,mean,std) for (_,_,_,mean,std) in self.models]
        self.collected_images = []

    def generate(self, guiding_images):
        base = Embedder.real_to_raw(torch.ones(
            (1,3,self.cfg.large_resolution,self.cfg.large_resolution),
            device=self.device)*0.5
        )
        gif = [torch.Tensor(Embedder.image_feats(model,self.normalize_fns_list[j](guiding_images.to("cuda")), vision_model).detach()).to("cuda") for j,(model,_,vision_model,_,_) in enumerate(self.models)]
        
        image_count = self.cfg.augmentation_copies
        batch_count = int(np.ceil(image_count/self.cfg.batch_size))


        tqdm_range = tqdm.tqdm(range(self.cfg.steps))
        for step in tqdm_range:

            total_pert = self.pm.compose(self.cfg.large_resolution)
            self.collected_images.append(Embedder.raw_to_real((base + total_pert)).detach().cpu().numpy())
            
            for it in range(batch_count):
                i1 = it*self.cfg.batch_size
                i2 = min([(it+1)*self.cfg.batch_size, image_count])

                for i_model,(model,_,vision_model,_,_) in enumerate(self.models):
                    model.eval()
                    image_to_augment = Embedder.raw_to_real(base + total_pert)
                    img_var = self.aug(image_to_augment, i2-i1)
                    loss = -1.0*self.loss_fn(model,vision_model,self.normalize_fns_list[i_model](img_var),gif[i_model])
            
                    loss = torch.mean(loss)
                    loss.backward(retain_graph=True)
            
            
            self.opt.step()
            self.sch.step()
            self.opt.zero_grad()

            if step % self.cfg.log_every == 0:
                self.logr.log_step(self.collected_images,step,loss,image_id=self.cfg.image_id)
        
        self.logr.log_resolution_images(self.perts,image_id=self.cfg.image_id,step=step)
        self.logr.log_final(self.collected_images,guiding_images,loss,self.cfg.steps,image_id=self.cfg.image_id)

        return self.collected_images