import matplotlib.pyplot as plt


# Create figure and axes
fig, ax = plt.subplots()

# Set figure background to white
fig.patch.set_facecolor('white')

# Set axis limits for a 22x22 data area centered at (0,0)
ax.set_xlim(-11, 11)
ax.set_ylim(-11, 11)

# Ensure equal aspect ratio to make the circle appear as a circle
ax.set_aspect('equal', adjustable='box')

# Create the red circle
# Center at (-14, -11) with radius 2.
# Note: With the current axis limits (-11, 11) for x and y,
# this circle will be entirely off-screen.
circle = plt.Circle((0, 0), radius=2, facecolor='red')

# Add the circle to the axes
ax.add_patch(circle)

# Turn off graph lines (axes, spines, ticks, grid lines)
ax.axis('off')

# Display the plot
plt.show()