import io
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="PCA Selfie Studio",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, modern styling
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background: rgba(37, 99, 235, 0.08);
            border: 1px solid rgba(37, 99, 235, 0.25);
            border-radius: 12px;
            padding: 12px 16px;
        }
        .subtitle { color: #94a3b8; font-size: 0.95rem; margin-top: -10px; margin-bottom: 18px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("PCA Selfie Studio")
st.markdown(
    '<div class="subtitle">Real-time image compression, eigenspace projection, and linear algebra diagnostics on your live photo.</div>',
    unsafe_allow_html=True,
)

@st.cache_data(show_spinner=False)
def decompose_channel(channel_matrix: np.ndarray):
    mean = np.mean(channel_matrix, axis=0)
    centered = channel_matrix - mean
    n_rows = centered.shape[0]
    cov = np.dot(centered.T, centered) / (n_rows - 1)
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]
    return mean, centered, cov, evals, evecs

def reconstruct_from_decomp(mean, centered, evals, evecs, k: int):
    top_k = evecs[:, :k]
    projected = np.dot(centered, top_k)
    reconstructed = np.dot(projected, top_k.T) + mean
    var_pct = (np.sum(evals[:k]) / np.sum(evals)) * 100
    return np.clip(reconstructed, 0, 255).astype(np.uint8), var_pct

def compute_metrics(orig: np.ndarray, recon: np.ndarray):
    diff = orig.astype(np.float64) - recon.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0 else float(20 * np.log10(255.0 / np.sqrt(mse)))
    return mse, psnr

# Sidebar: Input & Controls
with st.sidebar:
    st.header("1. Capture Photo")
    input_mode = st.radio("Source", ["Webcam Selfie", "Upload Image"], horizontal=True)
    if input_mode == "Webcam Selfie":
        photo_file = st.camera_input("Take a selfie")
    else:
        photo_file = st.file_uploader("Upload JPG / PNG", type=["jpg", "jpeg", "png"])

    st.divider()
    st.header("2. Compression Controls")
    color_mode = st.selectbox("Color Mode", ["Grayscale", "RGB (Color)"])
    target_var = st.slider("Auto-k Target Variance (%)", 70, 99, 95)
    use_auto_k = st.checkbox("Use Auto-k for Target Variance", value=True)

if photo_file is None:
    st.info("Take a selfie using the webcam (or switch to Upload Image) in the left sidebar to begin.")
    st.stop()

# Load single photo
img_rgb = Image.open(photo_file).convert("RGB")
img_gray = img_rgb.convert("L")
rgb_arr = np.array(img_rgb, dtype=np.float64)
gray_arr = np.array(img_gray, dtype=np.float64)
H, W = gray_arr.shape

# Decompose grayscale (used for core diagnostics, scree plot, and auto-k)
g_mean, g_centered, g_cov, g_evals, g_evecs = decompose_channel(gray_arr)
cum_var = np.cumsum(g_evals) / np.sum(g_evals) * 100
k_auto = int(np.searchsorted(cum_var, target_var) + 1)

with st.sidebar:
    if use_auto_k:
        k = k_auto
        st.success(f"Auto-k selected: **{k}** / {W} components")
    else:
        k = st.slider("Principal Components (k)", 1, min(200, W), min(k_auto, W))

# Reconstruct according to selected color mode
if color_mode == "Grayscale":
    recon_display, var_retained = reconstruct_from_decomp(g_mean, g_centered, g_evals, g_evecs, k)
    orig_display = gray_arr.astype(np.uint8)
    mse, psnr = compute_metrics(orig_display, recon_display)
    error_map = np.abs(gray_arr - recon_display.astype(np.float64))
else:
    r_channels, r_vars = [], []
    for c in range(3):
        cm, cc, _, ceval, cevec = decompose_channel(rgb_arr[:, :, c])
        rc, vc = reconstruct_from_decomp(cm, cc, ceval, cevec, k)
        r_channels.append(rc)
        r_vars.append(vc)
    recon_display = np.stack(r_channels, axis=2)
    orig_display = rgb_arr.astype(np.uint8)
    var_retained = float(np.mean(r_vars))
    mse, psnr = compute_metrics(orig_display, recon_display)
    error_map = np.mean(np.abs(rgb_arr - recon_display.astype(np.float64)), axis=2)

orig_elements = H * W
comp_elements = k * (H + W + 1)
mem_saved = max(0.0, (1 - comp_elements / orig_elements) * 100)

# Top KPI Row
m1, m2, m3, m4 = st.columns(4)
m1.metric("Components Used (k)", f"{k} / {W}")
m2.metric("Variance Retained", f"{var_retained:.2f}%")
m3.metric("Matrix Memory Saved", f"{mem_saved:.2f}%")
m4.metric("Quality (PSNR)", f"{psnr:.2f} dB")

# Multi-Tab Workspace
tab1, tab2, tab3, tab4 = st.tabs([
    "Overview & Compression",
    "Error & Quality Analytics",
    "Spectrum & Variance",
    "Linear Algebra Checks",
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Original Photo")
        st.image(orig_display, use_container_width=True)
    with c2:
        st.subheader(f"Reconstructed (k = {k})")
        st.image(recon_display, use_container_width=True)

    # Download button for reconstructed selfie
    buf = io.BytesIO()
    Image.fromarray(recon_display).save(buf, format="PNG")
    st.download_button(
        label="Download Compressed Photo (PNG)",
        data=buf.getvalue(),
        file_name=f"pca_selfie_k{k}.png",
        mime="image/png",
    )

with tab2:
    q1, q2 = st.columns(2)
    q1.metric("Mean Squared Error (MSE)", f"{mse:.2f}")
    q2.metric("Peak Signal-to-Noise Ratio (PSNR)", f"{psnr:.2f} dB")

    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(error_map, cmap="inferno")
    ax.set_title(f"Pixel-wise Absolute Error Heatmap (k = {k})")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    s1, s2 = st.columns(2)
    with s1:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        top_n = min(60, len(g_evals))
        ax1.plot(range(1, top_n + 1), g_evals[:top_n], marker="o", markersize=3, color="#2563eb")
        ax1.axvline(x=k, color="#dc2626", linestyle="--", label=f"Selected k = {k}")
        ax1.set_title("Scree Plot (Top Eigenvalues)")
        ax1.set_xlabel("Principal Component Index")
        ax1.set_ylabel("Eigenvalue Magnitude (λ)")
        ax1.grid(alpha=0.3)
        ax1.legend()
        st.pyplot(fig1)
        plt.close(fig1)

    with s2:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        max_n = min(100, len(cum_var))
        ax2.plot(range(1, max_n + 1), cum_var[:max_n], color="#16a34a", linewidth=2)
        ax2.axhline(y=target_var, color="#ea580c", linestyle=":", label=f"Target {target_var}%")
        ax2.axvline(x=k, color="#dc2626", linestyle="--", label=f"k = {k}")
        ax2.set_title("Cumulative Explained Variance")
        ax2.set_xlabel("Number of Eigenvectors (k)")
        ax2.set_ylabel("Variance Retained (%)")
        ax2.grid(alpha=0.3)
        ax2.legend()
        st.pyplot(fig2)
        plt.close(fig2)

with tab4:
    rank = int(np.linalg.matrix_rank(gray_arr))
    sym_err = float(np.max(np.abs(g_cov - g_cov.T)))
    ortho_err = float(np.max(np.abs(np.dot(g_evecs.T, g_evecs) - np.eye(g_cov.shape[0]))))
    diag_err = float(np.max(np.abs(g_cov - (g_evecs @ np.diag(g_evals) @ g_evecs.T))))

    st.subheader("Mathematical Verification on Current Photo")
    l1, l2, l3 = st.columns(3)
    l1.metric("Image Matrix Shape", f"{H} × {W}")
    l2.metric("Matrix Rank", f"{rank} / {min(H, W)}")
    l3.metric("Centered Mean Check", f"{np.mean(g_centered):.2e}")

    l4, l5, l6 = st.columns(3)
    l4.metric("Symmetry Error (C - Cᵀ)", f"{sym_err:.2e}")
    l5.metric("Orthogonality Error (VᵀV - I)", f"{ortho_err:.2e}")
    l6.metric("Diagonalization Error", f"{diag_err:.2e}")

    st.write(f"**Trace(C):** `{np.trace(g_cov):.2f}`  |  **Sum of Eigenvalues (Σλ):** `{np.sum(g_evals):.2f}`")
    st.caption(f"Storage comparison (single channel): {orig_elements:,} elements original vs {comp_elements:,} compressed.")
