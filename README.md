# 2D Seam Carving (Content-Aware Image Retargeting)

A Python implementation of content-aware image resizing in both horizontal and vertical dimensions using **Dynamic Programming** and the **Transpose Trick**.

---

## Project Task Summary
### Task 1: Homomorphic Filtering (Illumination Correction)
- **Objective:** Fix non-uniform illumination and shading variants in an image by separating illumination (low frequency) from reflectance (high frequency).
- **Implementation:** 1. Transformed the image into the **Log-domain** ($z_{log} = \ln(1 + I)$) to turn the multiplicative relationship between illumination and reflectance into an additive one.
  2. Applied a **2D Forward Fast Fourier Transform (FFT)** and shifted low frequencies to the center.
  3. Created a vectorized frequency meshgrid to apply a **High-Frequency Emphasis (HFE) Butterworth Filter ($H(u,v)$)**. This attenuates low frequencies ($\gamma_L = 0.5$) to remove illumination variations and amplifies high frequencies ($\gamma_H = 1.5$) to preserve sharp object edges.
  4. Executed an **Inverse FFT** and exponential mapping to return the filtered signal safely back to the spatial pixel intensity domain.


### Task 2: Seam Carving 
- **Objective:** Expand the seam carver to seamlessly scale to desired width *and* height.
- **Implementation:** Utilized **Dynamic Programming** to build a cumulative energy matrix ($M$). The algorithm tracks optimal paths where each step down minimizes the cumulative cost of its three upper neighbors. Backtracking from the minimum value in the last row determines the optimal vertical seam, which is then deleted across all color channels. Leveraged the **Transpose Trick**. To carve rows, the image is transposed , turning horizontal seams into vertical ones. 

### Task 3: Dual-Gradient Energy Mapping
- **Objective:** Quantify the "importance" of each pixel to ensure critical features (like an airplane or a person) are preserved while background pixels are prioritized for removal.
- **Implementation:** Computed Sobel-like derivative approximations for spatial gradients ($dx$ and $dy$) across all color channels. 
