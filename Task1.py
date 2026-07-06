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
    import matplotlib.pyplot as plt
    
    # Load as grayscale ('L') and normalize
    img = Image.open("Images/pexels-nomino-5933191.jpg").convert('L').resize((400, 300))
    corrupted_image = np.array(img) / 255.0

    print(f"Corrupted Image. Contrast range: [{np.min(corrupted_image):.2f}, {np.max(corrupted_image):.2f}]")
    
    # Run the filter
    restored_image = compute_homomorphic_filtering(corrupted_image)
    print(f'Filter Execution : Complete. Restored range : [{np.min(restored_image):.2f}, {np.max(restored_image):.2f}]')
    
    # Crucial step: Clip values to valid [0.0, 1.0] range for safe visualization
    restored_clipped = np.clip(restored_image, 0.0, 1.0)

    # Plotting side-by-side
    plt.figure(figsize=(10, 5))
    
    # Left subplot: Original
    plt.subplot(1, 2, 1)
    plt.imshow(corrupted_image, cmap='gray')
    plt.title('Original (Before Effect)')
    plt.axis('off') # Hides axis ticks
    
    # Right subplot: Filtered
    plt.subplot(1, 2, 2)
    plt.imshow(restored_clipped, cmap='gray')
    plt.title('Homomorphic Filter (After Effect)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show() # Launches the window