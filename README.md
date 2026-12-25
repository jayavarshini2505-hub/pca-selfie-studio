# PCA Selfie Studio

An interactive **Linear Algebra & Image Compression** web application built with **NumPy**, **Matplotlib**, and **Streamlit**. Capture a live selfie via webcam (or upload an image) and run the entire **Principal Component Analysis (PCA)** pipeline in real time on that exact photo—covering mean centering, covariance eigen-decomposition, matrix diagonalization checks, dimensionality reduction, and reconstruction error analytics.

---

## Key Features

- **Webcam-First Single-Image Pipeline:** Capture a live photo directly through the browser (`st.camera_input`) or upload a JPG/PNG. Every calculation runs strictly on the active photo with zero preloaded sample datasets.
- **Auto-$k$ Variance Optimizer:** Automatically computes the minimum number of principal components ($k$) needed to retain a user-defined target variance (e.g., 95%).
- **Grayscale & RGB Compression:** Reconstruct both grayscale and full-color RGB images with real-time **Variance Retained (%)**, **Matrix Memory Saved (%)**, and one-click PNG download.
- **Quality & Error Analytics:** Computes **Mean Squared Error (MSE)** and **Peak Signal-to-Noise Ratio (PSNR)** alongside a pixel-wise **Absolute Error Heatmap** highlighting where high-frequency details are lost.
- **Spectrum & Variance Plots:** Interactive **Scree Plot** (eigenvalue decay) and **Cumulative Explained Variance** curve with cutoff markers.
- **Formal Linear Algebra Verification:** Live numerical checks on your photo confirming:
  - Symmetry ($C = C^T$)
  - Orthogonality of eigenvectors ($V^T V = I$)
  - Matrix diagonalization ($C = P D P^T$)
  - Trace equality ($\text{Trace}(C) = \sum \lambda_i$)

---

## Mathematical Pipeline

Given an image matrix $X \in \mathbb{R}^{H \times W}$:

1. **Mean Centering:**
   $$X_c = X - \mu$$
   where $\mu$ is the column-wise mean vector.

2. **Symmetric Covariance Matrix:**
   $$C = \frac{1}{H - 1} X_c^T X_c$$

3. **Eigen-Decomposition (`numpy.linalg.eigh`):**
   $$C v_i = \lambda_i v_i$$
   Eigenvalues $\lambda_i$ and eigenvectors $v_i$ are sorted in descending order of magnitude.

4. **Eigenspace Projection & Reconstruction (Top-$k$):**
   $$Z = X_c V_k, \qquad \hat{X} = Z V_k^T + \mu$$

5. **Storage Compression Ratio:**
   $$\text{Memory Saved} = \left(1 - \frac{k(H + W + 1)}{H \times W}\right) \times 100\%$$

---

## Sample Verification Results

Tested on a `(480, 640)` captured selfie:

| Metric | Value |
| :--- | :--- |
| **Auto-$k$ (95% target variance)** | `12 / 640` components |
| **Grayscale Variance Retained** | `95.29%` |
| **Matrix Storage Saved** | `95.62%` |
| **PSNR at $k = 12$** | `29.61 dB` |
| **Symmetry Error ($\Vert{}C - C^T\Vert{}$)** | `0.00e+00` |
| **Orthogonality Error ($\Vert{}V^T V - I\Vert{}$)** | `3.33e-15` |
| **Diagonalization Error ($\Vert{}C - PDP^T\Vert{}$)** | `5.72e-11` |

---

## Tech Stack

- **Core Math:** Python, NumPy
- **Image Processing:** Pillow (PIL)
- **Visualization:** Matplotlib
- **Web Interface & Deployment:** Streamlit, Streamlit Community Cloud

---

## Project Structure

```text
pca-selfie-studio/
├── app.py              # Multi-tab Streamlit web application
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
