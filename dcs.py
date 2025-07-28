import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModel, AutoImageProcessor
import os
from torch.utils.data import Dataset, DataLoader

os.environ['TORCH_HOME'] = '/scratch/akr'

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
        output = dinov1_model.forward_features(image_tensor)
        cls_token = output[:, 0]
        patch_tokens = output[:, 1:]
    return cls_token, patch_tokens


# -------------------------------
# Load DINOv2 (ViT-B/14)
# -------------------------------
dinov2_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-vitb14", cache_dir="/scratch/akr")
dinov2_model = AutoModel.from_pretrained("facebook/dinov2-vitb14", cache_dir="/scratch/akr")
dinov2_model.eval()

def get_dinov2_embeddings(image_path: str):
    image = Image.open(image_path).convert("RGB")
    inputs = dinov2_processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = dinov2_model(**inputs)
        tokens = outputs.last_hidden_state
        cls_token = tokens[:, 0]
        patch_tokens = tokens[:, 1:]
    return cls_token, patch_tokens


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
    "output_cls/bus.jpg",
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

output_patch = [
    "output_patch/bus.jpg",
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

output_cp = [
    "output_cp/bus.jpg",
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


loader_gt = load_images(exp_img, batch_size=1)
it_gt = iter(loader_gt)
batch_gt = next(it_gt)

loader_cls = load_images(output_cls, batch_size=1)
it_cls = iter(loader_cls)
batch_cls = next(it_cls)

loader_patch = load_images(output_patch, batch_size=1)
it_patch = iter(loader_patch)
batch_patch = next(it_patch)

loader_cp = load_images(output_cp, batch_size=1)
it_cp = iter(loader_cp)
batch_cp = next(it_cp)


for i in range(len(exp_img)):
    exp_img_cls, exp_img_patch = get_dinov1_embeddings(exp_img[i])
    output_cls_cls, output_cls_patch = get_dinov1_embeddings(output_cls[i])
    output_patch_cls, output_patch_patch = get_dinov1_embeddings(output_patch[i])
    output_cp_cls, output_cp_patch = get_dinov1_embeddings(output_cp[i])

    print("--------------------------------")
    print(exp_img[i])
    print("gt vs cls: cls", torch.cosine_similarity(exp_img_cls, output_cls_cls, dim=1), "patch", torch.cosine_similarity(exp_img_patch, output_cls_patch, dim=1))
    print("gt vs patch: cls", torch.cosine_similarity(exp_img_cls, output_patch_cls, dim=1), "patch", torch.cosine_similarity(exp_img_patch, output_patch_patch, dim=1))
    print("gt vs cp: cls", torch.cosine_similarity(exp_img_cls, output_cp_cls, dim=1), "patch", torch.cosine_similarity(exp_img_patch, output_cp_patch, dim=1))