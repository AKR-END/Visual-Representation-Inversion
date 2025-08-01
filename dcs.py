import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModel, AutoImageProcessor
import os
from torch.utils.data import Dataset, DataLoader
import numpy as np

os.environ['TORCH_HOME'] = '/scratch/akr'


def seed_everything(seed=0, harsh=False):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    if harsh:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

# -------------------------------
# Load DINOv1 (ViT-B/16)
# -------------------------------
dinov1_model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')
dinov1_model.eval()

dinov1_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225))
])

def get_dinov1_embeddings(image_path: str):
    image = Image.open(image_path).convert("RGB")
    image_tensor = dinov1_transform(image).unsqueeze(0)

    with torch.no_grad():
        output = dinov1_model(image_tensor)
    return output


# -------------------------------
# Load DINOv2 (ViT-B/14)
# -------------------------------
dinov2_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base", cache_dir="/scratch/akr")
dinov2_model = AutoModel.from_pretrained("facebook/dinov2-base", cache_dir="/scratch/akr")
dinov2_model.eval()

def get_dinov2_embeddings(image_path: str):
    image = Image.open(image_path).convert("RGB")
    inputs = dinov2_processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = dinov2_model(**inputs)
        tokens = outputs.last_hidden_state
    return tokens[:, 0, :]


exp_img = [
    "exp_img/bus.jpg",
    "exp_img/dog.png",
    "exp_img/elephant.png",
    "exp_img/kite.png",
    "exp_img/man.png",
    "exp_img/owl.png",
    "exp_img/pizza.png",
    "exp_img/plane.png",
    "exp_img/stop.png",
    "exp_img/teddybear.png",
    "exp_img/truck.png",
    "exp_img/woman_dog.png",
]

output_cls = [
    "output_cls/bus.png",
    "output_cls/dog.png",
    "output_cls/elephant.png",
    "output_cls/kite.png",
    "output_cls/man.png",
    "output_cls/owl.png",
    "output_cls/pizza.png",
    "output_cls/plane.png",
    "output_cls/stop.png",
    "output_cls/teddybear.png",
    "output_cls/truck.png",
    "output_cls/woman_dog.png",
]

output_cp = [
    "output_cp/bus.png",
    "output_cp/dog.png",
    "output_cp/elephant.png",
    "output_cp/kite.png",
    "output_cp/man.png",
    "output_cp/owl.png",
    "output_cp/pizza.png",
    "output_cp/plane.png",
    "output_cp/stop.png",
    "output_cp/teddybear.png",
    "output_cp/truck.png",
    "output_cp/woman_dog.png",
]

output_patch = [
    "output_patch/bus.png",
    "output_patch/dog.png",
    "output_patch/elephant.png",
    "output_patch/kite.png",
    "output_patch/man.png",
    "output_patch/owl.png",
    "output_patch/pizza.png",
    "output_patch/plane.png",
    "output_patch/stop.png",
    "output_patch/teddybear.png",
    "output_patch/truck.png",
    "output_patch/woman_dog.png",
]

seed_everything(0, harsh=True)


for i in range(len(exp_img)):
    exp_img_1 = get_dinov2_embeddings(exp_img[i])
    output_cls_1 = get_dinov2_embeddings(output_cls[i])
    output_cp_1 = get_dinov2_embeddings(output_cp[i])
    output_patch_1 = get_dinov2_embeddings(output_patch[i])

    print("--------------------------------")
    print(exp_img[i])
    print("gt vs cls: ", torch.cosine_similarity(exp_img_1, output_cls_1, dim=1))
    print("gt vs cp: ", torch.cosine_similarity(exp_img_1, output_cp_1, dim=1))
    print("gt vs patch: ", torch.cosine_similarity(exp_img_1, output_patch_1, dim=1))