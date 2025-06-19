from PIL import Image, ImageDraw

img_size = 224
patch_size = 32
ball_radius = 8  # Ball diameter = 16, fits well in 32x32 patch

for idx in range(49):
    row = idx // 7
    col = idx % 7

    # Center of the patch
    patch_x = col * patch_size
    patch_y = row * patch_size
    center_x = patch_x + patch_size // 2
    center_y = patch_y + patch_size // 2

    # Create white image
    img = Image.new('RGB', (img_size, img_size), 'white')
    draw = ImageDraw.Draw(img)

    # Draw red ball
    left_up = (center_x - ball_radius, center_y - ball_radius)
    right_down = (center_x + ball_radius, center_y + ball_radius)
    draw.ellipse([left_up, right_down], fill='red')

    # Save image
    img.save(f'ball_patch_{idx:02d}.png')

