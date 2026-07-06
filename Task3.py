import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def compute_gradient_energy(image: np.ndarray) -> np.ndarray:
    Img = image.astype(np.float64)

    if Img.ndim == 3:
        energy = np.zeros((Img.shape[0], Img.shape[1]))
        for c in range(Img.shape[2]):
            energy += compute_gradient_energy(Img[:, :, c])
        return energy
    
    dx = np.zeros_like(Img)
    dx[:, 1:-1] = Img[:, 2:] - Img[:, :-2]
    dx[:, 0] = Img[:, 1] - Img[:, 0]
    dx[:, -1] = Img[:, -1] - Img[:, -2]

    dy = np.zeros_like(Img)
    dy[1:-1, :] = Img[2:, :] - Img[:-2, :]
    dy[0, :] = Img[1, :] - Img[0, :]
    dy[-1, :] = Img[-1, :] - Img[-2, :]

    return np.abs(dx) + np.abs(dy)

def find_vertical_seam(energy_map: np.ndarray) -> np.ndarray:
    rows, cols = energy_map.shape
    M = energy_map.copy()

    for i in range(1, rows):
        left_parents = M[i-1, :-2]
        center_parents = M[i-1, 1:-1]
        right_parents = M[i-1, 2:]

        inner_mins = np.minimum(np.minimum(left_parents, center_parents), right_parents)
        M[i, 1:-1] += inner_mins

        M[i, 0] += min(M[i-1, 0], M[i-1, 1])
        M[i, -1] += min(M[i-1, -2], M[i-1, -1])
    
    seam = np.zeros(rows, dtype=np.int32)
    seam[-1] = np.argmin(M[-1, :])

    for k in range(rows - 2, -1, -1):
        col = seam[k+1]
        start_col = max(0, col - 1)
        end_col = min(cols, col + 2)
        local_min_idx = np.argmin(M[k, start_col:end_col])
        seam[k] = start_col + local_min_idx

    return seam

def vertical_seam(image: np.ndarray, seam: np.ndarray) -> np.ndarray:
    rows, cols = image.shape[:2]

    if image.ndim == 3:
        channels = image.shape[2]
        output = np.zeros((rows, cols - 1, channels), dtype=image.dtype)
        for r in range(rows):
            c_idx = seam[r]
            output[r, :, 0] = np.delete(image[r, :, 0], c_idx)
            output[r, :, 1] = np.delete(image[r, :, 1], c_idx)
            output[r, :, 2] = np.delete(image[r, :, 2], c_idx)
    else:
        output = np.zeros((rows, cols - 1), dtype=image.dtype)
        for r in range(rows):
            c_idx = seam[r]
            output[r, :] = np.delete(image[r, :], c_idx)
    return output

# --- NEW FUNCTIONS FOR 2D SEAM CARVING USING THE TRANSPOSE TRICK ---

def transpose_image(image: np.ndarray) -> np.ndarray:
    """Transposes both 2D (grayscale) and 3D (RGB) images correctly."""
    if image.ndim == 3:
        return np.transpose(image, (1, 0, 2))  # Swap rows and columns, keep channels
    return image.T

def horizontal_seam(image: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """Removes a horizontal seam by transposing, pulling a vertical seam, and transposing back."""
    transposed = transpose_image(image)
    carved_transposed = vertical_seam(transposed, seam)
    return transpose_image(carved_transposed)


if __name__ == "__main__":
    # Load image
    img = Image.open("Images/aeroplane.jpg").convert('RGB')
    Original_Img = np.array(img)
    print(f"Original Image Dimensions: {Original_Img.shape}")

    initial_energy_map = compute_gradient_energy(Original_Img)

    current_image = Original_Img.copy()
    num_cols_to_carve = 50
    num_rows_to_carve = 50
    
    # 1. Carve Columns (Vertical Seams)
    for step in range(num_cols_to_carve):
        energy_map = compute_gradient_energy(current_image)
        target_seam = find_vertical_seam(energy_map)
        current_image = vertical_seam(current_image, target_seam)
        
    # 2. Carve Rows (Horizontal Seams)
    for step in range(num_rows_to_carve):
        transposed_img = transpose_image(current_image)
        energy_map = compute_gradient_energy(transposed_img)
        target_seam = find_vertical_seam(energy_map)
        current_image = horizontal_seam(current_image, target_seam)
    
    print(f"New Dimensions after 2D Seam Carving: {current_image.shape}")

    # Create a padded background to visually show the missing pixels
    # We make a white canvas matching the original size, then paste the carved image over it
    padded_result = np.ones_like(Original_Img) * 255  # White background
    h_carved, w_carved, _ = current_image.shape
    padded_result[0:h_carved, 0:w_carved] = current_image

    # Plotting the comparison
    plt.figure(figsize=(12, 6))
    
    # Panel 1: Original Image
    plt.subplot(1, 2, 1)
    plt.imshow(Original_Img)
    plt.title(f"Original Image\n{Original_Img.shape[1]}x{Original_Img.shape[0]}")
    plt.axis('on')  # Turn grid lines/axes on to physically track coordinates
    
    # Panel 2: Resized Image with Padded Border
    plt.subplot(1, 2, 2)
    plt.imshow(padded_result)
    plt.title(f"2D Carved Result (-50px width, -50px height)\nWhite area represents removed pixels")
    plt.axis('on')  # Axis helps verify the exact index where the image cuts off
    
    plt.tight_layout()
    plt.show()