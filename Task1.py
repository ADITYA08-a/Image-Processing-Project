import numpy as np
import urllib.request
from PIL import Image

def compute_homomorphic_filtering(image: np.ndarray, cutoff_d0: float = 30.0, order_n: int = 2, gamma_L: float = 0.5, gamma_H: float = 1.5, c_constant: float = 1.0) -> np.ndarray:
    """
    Applies a High-Frequency Emphasis (HFE) Butterworth Homomorphic Filter to fix non-uniform illumination.
    """
    image_float = image.astype(np.float64)

    # Step 1 : Log-domain transformation
    z_log = np.log1p(image_float)

    # Step 2 : 2D Forward Discrete Fourier Transform (Fixed to fft2)
    f_transform = np.fft.fft2(z_log)
    f_shift = np.fft.fftshift(f_transform)

    # Step 3 : Vectorized meshgrid generation (Fixed arrange -> arange)
    rows, cols = image.shape
    u_range = np.arange(rows) - (rows / 2.0)
    v_range = np.arange(cols) - (cols / 2.0)
    U, V = np.meshgrid(u_range, v_range, indexing='ij')

    D_uv = np.sqrt(U**2 + V**2)
    D_uv[D_uv == 0.0] = 1e-7 

    # Construct Filter
    butterworth_core = 1.0 - np.exp(-c_constant * ((D_uv / cutoff_d0) ** (2 * order_n)))
    H_uv = (gamma_H - gamma_L) * butterworth_core + gamma_L

    # Frequency domain filtering
    filtered_shift = f_shift * H_uv

    # Inverse mapping
    filtered_transform = np.fft.ifftshift(filtered_shift)
    z_filtered_log = np.fft.ifft2(filtered_transform)
    z_real = np.real(z_filtered_log)

    # Inverse log
    output_image = np.expm1(z_real)
    return output_image

if __name__ == '__main__':
    # Fetching a real image
    url = "https://upload.wikimedia.org/wikipedia/commons/b/b4/Severe_vignetting.jpg"
    print("Downloading sample image...")
    urllib.request.urlretrieve(url, "vignette_sample.jpg")
    
    img = Image.open("vignette_sample.jpg").convert('L').resize((400, 300))
    corrupted_image = np.array(img) / 255.0

    print(f"Corrupted Image. Contrast range: [{np.min(corrupted_image):.2f}, {np.max(corrupted_image):.2f}]")
    restored_image = compute_homomorphic_filtering(corrupted_image)
    print(f'Filter Execution : Complete. Restored range : [{np.min(restored_image):.2f}, {np.max(restored_image):.2f}]')