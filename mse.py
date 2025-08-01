import os
import torch
from PIL import Image
from torchvision import transforms

# === Configuration ===
ground_truth_dir = "exp_img"
generated_dir = "output_3"
image_ext = ('.png', '.jpg', '.jpeg')

# === Metric Initialization ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Preprocessing ===
transform = transforms.Compose([
    transforms.Resize((244, 244)),  # adjust as needed
    transforms.ToTensor(),
])

print("3")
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

    # Calculate MSE
    mse_score = torch.nn.functional.mse_loss(gt_img, gen_img).item()

    # === Formatted Output ===
    print("--------------------------------")
    print(f"{filename}")
    print(f"MSE={mse_score:.6f}")
    print("")  # empty line for separation