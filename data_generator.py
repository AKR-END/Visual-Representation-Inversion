import matplotlib.pyplot as plt
import numpy as np
import os

# Create output directory if it doesn't exist
output_dir = "ball_images"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Image parameters
image_size = 224
patch_size = 32
ball_radius = 8  # Radius of the red ball

# Calculate grid parameters
grid_size = image_size // patch_size  # 224 // 32 = 7
total_patches = grid_size * grid_size  # 7 * 7 = 49

# Create 49 images, one for each patch position
for patch_idx in range(total_patches):
    # Calculate patch position (row, col) in the grid
    row = patch_idx // grid_size
    col = patch_idx % grid_size
    
    # Create figure and axes
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Set figure background to white
    fig.patch.set_facecolor('white')
    
    # Set axis limits to match image size
    ax.set_xlim(0, image_size)
    ax.set_ylim(0, image_size)
    
    # Ensure equal aspect ratio
    ax.set_aspect('equal', adjustable='box')
    
    # Calculate the center of the current patch
    patch_center_x = col * patch_size + patch_size // 2
    patch_center_y = image_size - (row * patch_size + patch_size // 2)  # Flip Y-axis for image coordinates
    
    # Create the red circle centered in the current patch
    circle = plt.Circle((patch_center_x, patch_center_y), radius=ball_radius, facecolor='red')
    
    # Add the circle to the axes
    ax.add_patch(circle)
    
    # Turn off graph lines
    ax.axis('off')
    
    # Save the image
    filename = f"{output_dir}/ball_patch_{patch_idx:02d}.png"
    plt.savefig(filename, dpi=100, bbox_inches='tight', pad_inches=0, facecolor='white')
    plt.close()

print(f"Created {total_patches} images in the '{output_dir}' directory")
print("Each image is 224x224 pixels with a red ball centered in one of the 49 patch blocks")

# Create the final image with all 49 balls in a 7x7 grid
print("\nCreating final image with all 49 balls...")

# Create figure and axes for the final image
fig, ax = plt.subplots(figsize=(8, 8))

# Set figure background to white
fig.patch.set_facecolor('white')

# Set axis limits to match image size
ax.set_xlim(0, image_size)
ax.set_ylim(0, image_size)

# Ensure equal aspect ratio
ax.set_aspect('equal', adjustable='box')

# Add all 49 red balls in their grid positions
for patch_idx in range(total_patches):
    # Calculate patch position (row, col) in the grid
    row = patch_idx // grid_size
    col = patch_idx % grid_size
    
    # Calculate the center of the current patch
    patch_center_x = col * patch_size + patch_size // 2
    patch_center_y = image_size - (row * patch_size + patch_size // 2)  # Flip Y-axis for image coordinates
    
    # Create the red circle centered in the current patch
    circle = plt.Circle((patch_center_x, patch_center_y), radius=ball_radius, facecolor='red')
    
    # Add the circle to the axes
    ax.add_patch(circle)

# Turn off graph lines
ax.axis('off')

# Save the final image
final_filename = f"{output_dir}/all_49_balls_grid.png"
plt.savefig(final_filename, dpi=100, bbox_inches='tight', pad_inches=0, facecolor='white')
plt.close()

print(f"Final image saved as '{final_filename}'")
print("This image shows all 49 red balls in their 7x7 grid positions")