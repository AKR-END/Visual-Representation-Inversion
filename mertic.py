import os
import torch
from PIL import Image
from torchvision import transforms
import timm
import torchvision.transforms.functional as F

# import lpips
# from pytorch_msssim import ssim, ms_ssim
# from dists import DISTS

# === Configuration ===
ground_truth_dir = "exp_img"
generated_dir = "output_3"
image_ext = ('.png', '.jpg', '.jpeg')
# lpips_model = 'alex'  # 'alex', 'vgg', or 'squeeze'

# === Metric Initialization ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.hub.set_dir("/scratch/akr")  # affects torch.hub cache used by timm internally
mae_model = timm.create_model("mae_vit_large_patch16", pretrained=True)
# lpips_fn = lpips.LPIPS(net=lpips_model).to(device).eval()
# dists_fn = DISTS().to(device).eval()

# === Preprocessing ===
transform = transforms.Compose([
    transforms.Resize((244, 244)),  # adjust as needed
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)  # to [-1, 1] for LPIPS/DISTS
])

def get_mae_embedding(img_tensor):
    # img_tensor assumed normalized to [0,1], resized appropriately
    # MAE expects ImageNet normalization
    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                          std=(0.229, 0.224, 0.225))
    x = imagenet_norm(img_tensor.squeeze(0)).unsqueeze(0)  # keep batch dim
    with torch.no_grad():
        # timm's mae returns a tuple (encoder_output, recon), depending on version.
        # Access the encoder output. If model returns only one tensor, use that.
        out = mae_model.forward_features(x)  # shape: [1, embed_dim] or per implementation
        # If you want patch-level: some MAE variants expose patch tokens; adapt accordingly.
    return out  # [1, D]

def cosine_similarity(a, b):
    return F.cosine_similarity(a, b, dim=1).item()

# === Loop Through Image Pairs ===
for filename in sorted(os.listdir(ground_truth_dir)):
    if not filename.lower().endswith(image_ext):
        continue

    gt_path = os.path.join(ground_truth_dir, filename)
    gen_path = os.path.join(generated_dir, filename)

    if not os.path.exists(gen_path):
        print(f"⚠️ Skipping {filename}: no corresponding generated image.")
        continue

    # Load and preprocess
    gt_img = transform(Image.open(gt_path).convert('RGB')).unsqueeze(0).to(device)
    gen_img = transform(Image.open(gen_path).convert('RGB')).unsqueeze(0).to(device)

    with torch.no_grad():
        gt_embedding = get_mae_embedding(gt_img)
        gen_embedding = get_mae_embedding(gen_img)
        similarity = cosine_similarity(gt_embedding, gen_embedding)
        # lpips_score = lpips_fn(gt_img, gen_img).item()
        # dists_score = dists_fn(gt_img, gen_img).item()

        # Convert [-1, 1] to [0, 1] for SSIM metrics
        # denorm = lambda x: (x * 0.5 + 0.5).clamp(0, 1)
        # ssim_score = ssim(denorm(gt_img), denorm(gen_img), data_range=1.0).item()
        # ms_ssim_score = ms_ssim(denorm(gt_img), denorm(gen_img), data_range=1.0).item()

    # === Formatted Output ===
    print(f"{filename}")
    print(f"Cosine Similarity: {similarity:.4f}")
    # print(f"LPIPS={lpips_score:.4f}")
    # print(f"SSIM={ssim_score:.4f}")
    # print(f"MS-SSIM={ms_ssim_score:.4f}")
    # print(f"DISTS={dists_score:.4f}")
    print("")  # empty line for separation