# main.py
import wandb
from seed        import Seeder
from models      import ModelLoader
from data_loader import DataLoaderFactory
from generate    import ImageGenerator

class Experiment:
    def __init__(self):
        self.seeder = Seeder(42, harsh=False)
        self.loader = ModelLoader(device="cuda")
        self.device = "cuda"

    def run(self):
        wandb.login()
        sweep_cfg = {
          "method": "grid",
            "metric": {
            "name": "loss",
            "goal": "minimize",
            },
            "name": "Higher_lr",
            "parameters": {
                "large_resolution": {"values": [224]},
                "resolutions": {"values": [[1,3,7,14,28,56,112,224]]},
                "batch_size": {"values": [32]},
                "lr": {"values": [3,2,1]},
                "steps": {"values": [3000]},
                "jitter_scale": {"values": [0]},
                "noise_scale": {"values": [0.2]},
                "augmentation_copies": {"values": [32]},
                "step_to_show": {"values": [100]},
                "alpha": {"values": [0.4]},
            }
        }
        sweep_id = wandb.sweep(sweep_cfg, project="Paper_experiments")
        wandb.agent(sweep_id, function=self._train)

    def _train(self):
        run = wandb.init()
        cfg = run.config
        self.seeder.apply()

        models = self.loader.load([("OpenAI-ViT-B/32", None)])
        gen    = ImageGenerator(models, cfg)

        paths = ["../exp_img/bus.jpg", "../exp_img/dog.png", "../exp_img/elephant.png", "../exp_img/kite.png", "../exp_img/man.png", "../exp_img/owl.png", "../exp_img/pizza.png", "../exp_img/plane.png", "../exp_img/stop.png", "../exp_img/teddybear.png", "../exp_img/truck.png", "../exp_img/woman_dog.png"]

        video_frames = ["../video_frames/thumb_0002.png", "../video_frames/thumb_0003.png"]

        loader = DataLoaderFactory.get(paths, batch_size=1)

        for i, batch in enumerate(loader):
            img_id = paths[i].split("/")[-1].split(".")[0]
            cfg.image_id = img_id
            out = gen.generate(guiding_images=batch)

if __name__ == "__main__":
    Experiment().run()
