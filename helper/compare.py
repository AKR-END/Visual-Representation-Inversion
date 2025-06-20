from PIL import Image, ImageDraw, ImageFont
import os

grid_size = 7
patch_dirs = {'C_OI': '../output_images/cls_MSE', 'C_P_OI': '../output_images/cls_patch_MSE', 'P_OI': '../output_images/patch_MSE'}  # relative to this script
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

grid_wide.save(os.path.join("../output_images",'grid_compare_wide_MSE.png'))
print('Saved grid image to', os.path.join("DAS", 'grid_compare_wide.png'))

# --- New vertical grid: 49 rows of 4 images each ---
vertical_rows = []
for idx in range(grid_size * grid_size):
    # Load images
    img_cls = Image.open(os.path.join(patch_dirs['C_OI'], f'patch_{idx:02d}.png'))
    img_cls_patch = Image.open(os.path.join(patch_dirs['C_P_OI'], f'patch_{idx:02d}.png'))
    img_patch = Image.open(os.path.join(patch_dirs['P_OI'], f'patch_{idx:02d}.png'))
    w, h = img_cls.size
    # Crop halves
    right_cls = img_cls.crop((w//2, 0, w, h))
    left_cls = img_cls.crop((0, 0, w//2, h))
    left_cls_patch = img_cls_patch.crop((0, 0, w//2, h))
    left_patch = img_patch.crop((0, 0, w//2, h))
    # Concatenate horizontally
    row_img = Image.new('RGB', (w//2*4, h))
    row_img.paste(right_cls, (0, 0))
    row_img.paste(left_cls, (w//2, 0))
    row_img.paste(left_cls_patch, (w, 0))
    row_img.paste(left_patch, (w//2*3, 0))
    vertical_rows.append(row_img)

# Stack all rows vertically
vertical_grid = Image.new('RGB', (w//2*4, h*len(vertical_rows)))
for i, row_img in enumerate(vertical_rows):
    vertical_grid.paste(row_img, (0, i*h))

# Add heading row
heading_labels = ['Ground Truth', 'CLS token', 'CLS+Patch Tokens', 'Patch Tokens']
heading_img = Image.new('RGB', (w//2*4, h), color='white')
draw = ImageDraw.Draw(heading_img)
# Try to use a default font
try:
    font = ImageFont.truetype("arial.ttf", size=24)
except:
    font = ImageFont.load_default()
for i, label in enumerate(heading_labels):
    bbox = font.getbbox(label)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (w//2)*i + ((w//2) - text_w)//2
    y = (h - text_h)//2
    draw.text((x, y), label, fill='black', font=font)

# Combine heading and grid
vertical_grid_with_heading = Image.new('RGB', (w//2*4, h*(len(vertical_rows)+1)), color='white')
vertical_grid_with_heading.paste(heading_img, (0, 0))
vertical_grid_with_heading.paste(vertical_grid, (0, h))

vertical_grid_with_heading.save(os.path.join("../output_images",'grid_compare_vertical_MSE.png'))
print('Saved vertical grid image to', os.path.join('DAS', 'grid_compare_vertical.png'))

# Split into subplots of 7 rows each (plus heading)
rows_per_subplot = 7
num_subplots = len(vertical_rows) // rows_per_subplot
for i in range(num_subplots):
    subplot_img = Image.new('RGB', (w//2*4, h*(rows_per_subplot+1)), color='white')
    subplot_img.paste(heading_img, (0, 0))
    for j in range(rows_per_subplot):
        subplot_img.paste(vertical_rows[i*rows_per_subplot + j], (0, (j+1)*h))
    subplot_img.save(f'grid_compare_vertical_part{i+1}.png')
    print(f'Saved subplot {i+1} to', os.path.join('DAS', f'grid_compare_vertical_MSE_part{i+1}.png')) 