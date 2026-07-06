# 2D Seam Carving (Content-Aware Image Retargeting)

A Python implementation of content-aware image resizing in both horizontal and vertical dimensions using **Dynamic Programming** and the **Transpose Trick**.

---

## Project Task Summary
### Task 1: Dual-Gradient Energy Mapping
- **Objective:** Quantify the "importance" of each pixel to ensure critical features (like an airplane or a person) are preserved while background pixels are prioritized for removal.
- **Implementation:** Computed Sobel-like derivative approximations for spatial gradients ($dx$ and $dy$) across all color channels. The final energy map is the sum of absolute backward/forward differences:  


### Task 2: 1D Seam Carving (Vertical Columns)
- **Objective:** Reduce image width by finding and removing the path of least energy from top to bottom.
- **Implementation:** Utilized **Dynamic Programming** to build a cumulative energy matrix ($M$). The algorithm tracks optimal paths where each step down minimizes the cumulative cost of its three upper neighbors. Backtracking from the minimum value in the last row determines the optimal vertical seam, which is then deleted across all color channels.

### Task 3: 2D Seam Carving (Horizontal Rows via Transpose Trick)
- **Objective:** Expand the seam carver to seamlessly scale to desired width *and* height.
- **Implementation:** Leveraged the **Transpose Trick**. To carve rows, the image is transposed , turning horizontal seams into vertical ones. 
