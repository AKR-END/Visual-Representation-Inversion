from PIL import Image, ImageDraw
import os

grid_size = 7
patch_dirs = {'C_OI': 'output_images/cls', 'C_P_OI': 'output_images/cls_patch', 'P_OI': 'output_images/patch'}  # relative to this script
patch_filenames = [f'patch_{i:02d}.png' for i in range(grid_size * grid_size)]

# Load all left halves for each set
patches = {k: [] for k in patch_dirs}
for k, d in patch_dirs.items():
    for fname in patch_filenames:
        img = Image.open(os.path.join(d, fname))
        w, h = img.size
        left_half = img.crop((0, 0, w // 2, h))
        patches[k].append(left_half)

# Assume all left halves are the same size
patch_w, patch_h = patches['C_OI'][0].size

# 7x7 grid where each cell is a horizontal concat of C_OI, C_P_OI, P_OI (left halves only)
cell_w = patch_w * 3
compare_grid = Image.new('RGB', (cell_w * grid_size, patch_h * grid_size))
for idx in range(grid_size * grid_size):
    row = idx // grid_size
    col = idx % grid_size
    imgs = [patches['C_OI'][idx], patches['C_P_OI'][idx], patches['P_OI'][idx]]
    cell = Image.new('RGB', (cell_w, patch_h))
    for i, img in enumerate(imgs):
        cell.paste(img, (i * patch_w, 0))
    compare_grid.paste(cell, (col * cell_w, row * patch_h))
compare_grid.save(os.path.join(patch_dirs['P_OI'], 'grid_compare.png'))
print('Saved grid image to', os.path.join("DAS", 'grid_compare.png'))

# 7x21 grid: 7x7 grid from each set, side by side (C_OI, C_P_OI, P_OI) (left halves only)
grid_wide = Image.new('RGB', (patch_w * grid_size * 3, patch_h * grid_size))
for i, k in enumerate(['C_OI', 'C_P_OI', 'P_OI']):
    for idx, img in enumerate(patches[k]):
        row = idx // grid_size
        col = idx % grid_size
        grid_wide.paste(img, ((col + i * grid_size) * patch_w, row * patch_h))

# Draw vertical lines to separate the 3 grids
line_xs = [patch_w * grid_size, patch_w * grid_size * 2]
draw = ImageDraw.Draw(grid_wide)
for x in line_xs:
    draw.line([(x, 0), (x, patch_h * grid_size)], fill=(255, 0, 0), width=4)

grid_wide.save(os.path.join(patch_dirs['P_OI'], 'grid_compare_wide.png'))
print('Saved grid image to', os.path.join("DAS", 'grid_compare_wide.png')) 