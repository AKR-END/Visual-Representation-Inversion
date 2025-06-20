from PIL import Image
import numpy as np
import os

grid_size = 7
patch_dir = '../output_images/vanilla'  # relative to DAS/code
patch_filenames = [f'patch_{i:02d}.png' for i in range(grid_size * grid_size)]

# Load all patches and crop to left and right halves
full_patches = []
left_patches = []
right_patches = []
for fname in patch_filenames:
    img = Image.open(os.path.join(patch_dir, fname))
    w, h = img.size
    full_patches.append(img)
    left_half = img.crop((0, 0, w // 2, h))
    right_half = img.crop((w // 2, 0, w, h))
    left_patches.append(left_half)
    right_patches.append(right_half)

patch_w, patch_h = full_patches[0].size

# 7x7 grid of full images
grid_full = Image.new('RGB', (patch_w * grid_size, patch_h * grid_size))
for idx, patch in enumerate(full_patches):
    row = idx // grid_size
    col = idx % grid_size
    grid_full.paste(patch, (col * patch_w, row * patch_h))
grid_full.save(os.path.join(patch_dir, 'grid.png'))
print('Saved grid image to', os.path.join(patch_dir, 'grid.png'))

# 7x7 grid of left halves
grid_left = Image.new('RGB', (patch_w // 2 * grid_size, patch_h * grid_size))
for idx, patch in enumerate(left_patches):
    row = idx // grid_size
    col = idx % grid_size
    grid_left.paste(patch, (col * (patch_w // 2), row * patch_h))
grid_left.save(os.path.join(patch_dir, 'grid_left_half.png'))
print('Saved grid image to', os.path.join(patch_dir, 'grid_left_half.png'))

# 7x7 grid of right halves
grid_right = Image.new('RGB', (patch_w // 2 * grid_size, patch_h * grid_size))
for idx, patch in enumerate(right_patches):
    row = idx // grid_size
    col = idx % grid_size
    grid_right.paste(patch, (col * (patch_w // 2), row * patch_h))
grid_right.save(os.path.join(patch_dir, 'grid_right_half.png'))
print('Saved grid image to', os.path.join(patch_dir, 'grid_right_half.png'))

# 7x14 grid: left halves on left, right halves on right
grid_lr = Image.new('RGB', (patch_w // 2 * grid_size * 2, patch_h * grid_size))
for idx in range(grid_size * grid_size):
    row = idx // grid_size
    col = idx % grid_size
    # Left half
    grid_lr.paste(left_patches[idx], (col * (patch_w // 2), row * patch_h))
    # Right half
    grid_lr.paste(right_patches[idx], ((col + grid_size) * (patch_w // 2), row * patch_h))
grid_lr.save(os.path.join(patch_dir, 'grid_left_right.png'))
print('Saved grid image to', os.path.join(patch_dir, 'grid_left_right.png'))
