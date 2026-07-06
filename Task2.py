import numpy as np
import urllib.request
from PIL import Image

def custom_affine_warp(image: np.ndarray, M: np.ndarray, output_shape: tuple) -> np.ndarray:
    """
    Warps a grayscale image using a 3x3 affine transformation matrix M via backward mapping.
    """
    out_rows, out_cols = output_shape
    in_rows, in_cols = image.shape

    M_inverse = np.linalg.inv(M)

    # Fixed arrange -> arange
    x_prime, y_prime = np.meshgrid(np.arange(out_cols), np.arange(out_rows))
    ones = np.ones_like(x_prime)
    destination_coordinates = np.stack([x_prime.flatten(), y_prime.flatten(), ones.flatten()])

    source_coordinates = M_inverse @ destination_coordinates

    # Fixed slicing from :1 to :
    source_x = source_coordinates[0, :]
    source_y = source_coordinates[1, :]

    src_x0 = np.floor(source_x).astype(np.int32)
    src_x1 = src_x0 + 1
    src_y0 = np.floor(source_y).astype(np.int32)
    src_y1 = src_y0 + 1

    dx = source_x - src_x0
    dy = source_y - src_y0

    # Fixed bound checks to avoid index errors
    valid_mask = (src_x0 >= 0) & (src_x1 < in_cols) & (src_y0 >= 0) & (src_y1 < in_rows)

    flat_output = np.zeros(out_rows * out_cols, dtype=np.float64)
    idx_valid = np.where(valid_mask)[0]
    
    if len(idx_valid) == 0:
        return flat_output.reshape(out_rows, out_cols)
    
    v_x0, v_x1 = src_x0[idx_valid], src_x1[idx_valid]
    v_y0, v_y1 = src_y0[idx_valid], src_y1[idx_valid]
    v_dx, v_dy = dx[idx_valid], dy[idx_valid]

    I_top_left = image[v_y0, v_x0]
    I_top_right = image[v_y0, v_x1]
    I_bottom_left = image[v_y1, v_x0]
    I_bottom_right = image[v_y1, v_x1]

    Interpolated_Values = ((1.0 - v_dx) * (1.0 - v_dy) * I_top_left +
                           v_dx * (1.0 - v_dy) * I_top_right +
                           (1.0 - v_dx) * v_dy * I_bottom_left +
                           v_dx * v_dy * I_bottom_right)
    
    flat_output[idx_valid] = Interpolated_Values
    return flat_output.reshape(out_rows, out_cols)

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Load and normalize image
    img = Image.open("Images/Task2_image.png").convert('L')
    image_np = np.array(img) / 255.0

    # Define a basic 3x3 Rotation/Scale Matrix (15 degrees rotation + translation)
    theta = np.radians(15)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    M = np.array([
        [cos_theta, -sin_theta, 10],
        [sin_theta, cos_theta, 10],
        [0, 0, 1]
    ])

    # Run the warp engine
    warped = custom_affine_warp(image_np, M, image_np.shape)
    print(f"Warp complete. Output shape: {warped.shape}")
    
    # Clip values defensively to a clean [0.0, 1.0] range
    warped_clipped = np.clip(warped, 0.0, 1.0)

    # Plotting side-by-side
    plt.figure(figsize=(10, 5))
    
    # Left Subplot: Original Image
    plt.subplot(1, 2, 1)
    plt.imshow(image_np, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    
    # Right Subplot: Warped Image
    plt.subplot(1, 2, 2)
    plt.imshow(warped_clipped, cmap='gray')
    plt.title('Warped Image (Affine Transform)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show() # Opens the interactive viewer window