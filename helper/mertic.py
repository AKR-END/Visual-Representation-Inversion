import os
import torch
from PIL import Image
from torchvision import transforms
import timm
import torchvision.transforms.functional as F
from transformers import AutoImageProcessor, ViTMAEModel

# import lpips
# from pytorch_msssim import ssim, ms_ssim
# from dists import DISTS
# === Configuration ===
ground_truth_dir = "../exp_img"
generated_dir = "../output_patch"
image_ext = ('.png', '.jpg', '.jpeg')
output_file = "cosine_similarity_results.txt"  # Output file for results
# lpips_model = 'alex'  # 'alex', 'vgg', or 'squeeze'

# === Metric Initialization ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.hub.set_dir("/scratch/akr")  # affects torch.hub cache used by timm internally
repo = "facebook/vit-mae-large"
processor = AutoImageProcessor.from_pretrained(repo)  # handles resizing/normalization
model = ViTMAEModel.from_pretrained(repo).to(device)
model.eval()
# lpips_fn = lpips.LPIPS(net=lpips_model).to(device).eval()
# dists_fn = DISTS().to(device).eval()

# === Preprocessing ===
transform = transforms.Compose([
    transforms.Resize((244, 244)),  # adjust as needed
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)  # to [-1, 1] for LPIPS/DISTS
])

def get_mae_embedding_pooled(pil_image):
    inputs = processor(images=pil_image, return_tensors="pt")  # includes pixel_values
    pixel_values = inputs.pixel_values.to(device)

    # get embeddings
    with torch.no_grad():
        output = model(pixel_values=pixel_values)  # returns BaseModelOutput
        last_hidden = output.last_hidden_state  # shape [1, seq_len, hidden_dim]
        cls_embedding = last_hidden[:, 0, :]      # global image embedding, shape [1, hidden_dim]
        patch_embeddings = last_hidden[:, 1:, :]  # per-patch embeddings

    return cls_embedding  # use cosine / L2

def cosine_similarity(a, b):
    return torch.cosine_similarity(a, b, dim=1).item()
with open(output_file, 'a') as f:
    f.write("patch\n")
# === Loop Through Image Pairs ===
for filename in sorted(os.listdir(ground_truth_dir)):
    if not filename.lower().endswith(image_ext):
        continue

    gt_path = os.path.join(ground_truth_dir, filename)
    gen_path = os.path.join(generated_dir, filename)

    if not os.path.exists(gen_path):
        with open(output_file, 'a') as f:
            f.write(f"⚠️ Skipping {filename}: no corresponding generated image.\n")
        continue

    # Load and preprocess
    gt_img = Image.open(gt_path).convert('RGB')
    gen_img = Image.open(gen_path).convert('RGB')

    with torch.no_grad():
        gt_embedding = get_mae_embedding_pooled(gt_img)
        gen_embedding = get_mae_embedding_pooled(gen_img)
        similarity = cosine_similarity(gt_embedding, gen_embedding)
        # lpips_score = lpips_fn(gt_img, gen_img).item()
        # dists_score = dists_fn(gt_img, gen_img).item()

        # Convert [-1, 1] to [0, 1] for SSIM metrics
        # denorm = lambda x: (x * 0.5 + 0.5).clamp(0, 1)
        # ssim_score = ssim(denorm(gt_img), denorm(gen_img), data_range=1.0).item()
        # ms_ssim_score = ms_ssim(denorm(gt_img), denorm(gen_img), data_range=1.0).item()

    # === Formatted Output ===
    with open(output_file, 'a') as f:
        f.write(f"{filename}\n")
        f.write(f"Cosine Similarity: {similarity:.4f}\n")
        # f.write(f"LPIPS={lpips_score:.4f}\n")
        # f.write(f"SSIM={ssim_score:.4f}\n")
        # f.write(f"MS-SSIM={ms_ssim_score:.4f}\n")
        # f.write(f"DISTS={dists_score:.4f}\n")
        f.write("\n")  # empty line for separation