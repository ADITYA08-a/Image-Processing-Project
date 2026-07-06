import numpy as np
import urllib.request
from PIL import Image

def compute_gradient_energy(image: np.ndarray) -> np.ndarray:
    Img = image.astype(np.float64)

    if Img.ndim == 3:
        energy = np.zeros((Img.shape[0], Img.shape[1]))
        for c in range(Img.shape[2]):
            energy += compute_gradient_energy(Img[:, :, c])
        return energy
    
    dx = np.zeros_like(Img)
    # Fixed slicing from 2 to 2:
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
    # Fixed: copy the energy map array instead of saving shape tuple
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

if __name__ == "__main__":
    url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"
    print("Downloading sample image...")
    urllib.request.urlretrieve(url, "seam_sample.png")
    img = Image.open("seam_sample.png").convert('RGB')
    Original_Img = np.array(img)
    
    print(f"Original Image Dimensions: {Original_Img.shape}")

    current_image = Original_Img.copy()
    for step in range(20):  # Carving 20 columns
        energy_map = compute_gradient_energy(current_image)
        target_seam = find_vertical_seam(energy_map)
        current_image = vertical_seam(current_image, target_seam)
    
    print(f"New Dimensions after Seam Carving: {current_image.shape}")