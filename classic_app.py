import streamlit as st
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import io
from streamlit_cropper import st_cropper

from src import noise, denoise, filters
from src.utils import pil_to_numpy

# --- Page Configuration ---
st.set_page_config(page_title="Image Analysis", page_icon="📊", layout="wide")

# --- Noise and Filter Maps ---
NOISE_OPTIONS = {
    "None": None,
    "Gaussian Noise": noise.add_gaussian_noise,
    "Rayleigh Noise": noise.add_rayleigh_noise,
    "Gamma Noise": noise.add_gamma_noise,
    "Exponential Noise": noise.add_exponential_noise,
    "Uniform Noise": noise.add_uniform_noise,
    "Poisson Noise": noise.add_poisson_noise,
    "Salt & Pepper Noise": noise.add_salt_and_pepper_noise,
}

FILTER_OPTIONS = {
    "None": None,
    # Linear Filters
    "Arithmetic Mean Filter": filters.apply_arithmetic_filter,
    "Geometric Mean Filter": filters.apply_geometric_filter,
    "Harmonic Mean Filter": filters.apply_harmonic_filter,
    "Contraharmonic Mean Filter": filters.apply_contraharmonic_filter,
    # Non-Linear Filters
    "Median Filter": filters.apply_median_filter,
    "Min Filter": filters.apply_min_filter,
    "Max Filter": filters.apply_max_filter,
    "Midpoint Filter": filters.apply_midpoint_filter,
    "Alpha Trimmed Mean Filter": filters.apply_alpha_trimmed_mean_filter,
    "Adaptive Filter": filters.apply_adaptive_filter,
    # Frequency Filters
    "Bandpass Filter": filters.apply_bandpass_filter,
    "Bandreject Filter": filters.apply_bandreject_filter,
    "Wiener Filter": filters.apply_wiener_filter,
    "Kalman Filter": filters.apply_kalman_filter,
}

DENOISE_OPTIONS = {
    "None": None,
    "Gaussian Denoise": denoise.remove_gaussian_noise,
    "Rayleigh Denoise": denoise.remove_rayleigh_noise,
    "Gamma Denoise": denoise.remove_gamma_noise,
    "Exponential Denoise": denoise.remove_exponential_noise,
    "Uniform Denoise": denoise.remove_uniform_noise,
    "Poisson Denoise": denoise.remove_poisson_noise,
    "Salt & Pepper Denoise": denoise.remove_salt_and_pepper_noise,
}


def create_histogram(image_array, title):
    """Creates a single histogram figure for a grayscale image array."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    mean_val = np.mean(image_array)
    median_val = np.median(image_array)
    std_val = np.std(image_array)
    total_pixels = image_array.size

    ax.hist(image_array.ravel(), bins=256, range=(0, 255), density=True, color='navy', alpha=0.9)
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=1, label='Mean')
    ax.axvline(median_val, color='green', linestyle='--', linewidth=1, label='Median')
    ax.legend(fontsize=7, loc='upper right')

    ax.set_title(f"{title}\nMean: {mean_val:.1f} | Median: {median_val:.1f}\n"
                 f"Std Dev: {std_val:.1f} | Total Pixels: {total_pixels:,}",
                 color='black', fontsize=8, pad=8)
    ax.set_xlabel("Pixel Intensity", color='black', fontsize=7)
    ax.set_ylabel("Normalized Frequency", color='black', fontsize=7)
    ax.tick_params(axis='both', colors='black', labelsize=6)
    for spine in ax.spines.values():
        spine.set_color('black')
        spine.set_linewidth(1)

    plt.tight_layout()
    return fig


def create_metrics_table(metrics_data):
    """Creates a matplotlib figure containing the metrics table."""
    fig, ax = plt.subplots(figsize=(8, 2.5))
    fig.patch.set_facecolor('#0e1117')
    ax.axis('off')

    col_labels = ["Metric", "Original", "Modified", "Quality"]
    table = ax.table(
        cellText=metrics_data,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
        colWidths=[0.25, 0.25, 0.25, 0.25],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.6)

    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor('gray')
        if i == 0:
            cell.set_facecolor('#333333')
            cell.set_text_props(weight='bold', color='white')
        else:
            cell.set_facecolor('#1a1a2e')
            cell.set_text_props(color='white')

    plt.tight_layout()
    return fig


def compute_metrics(original_gray, modified_gray):
    """Compute image quality metrics between original and modified grayscale arrays."""
    orig = original_gray.astype(np.float64)
    mod = modified_gray.astype(np.float64)

    orig_mean = np.mean(orig)
    mod_mean = np.mean(mod)
    orig_std = np.std(orig)
    mod_std = np.std(mod)

    mse = np.mean((orig - mod) ** 2)

    if mse == 0:
        psnr = float('inf')
        snr = float('inf')
    else:
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        signal_power = np.mean(orig ** 2)
        snr = 10 * np.log10(signal_power / mse)

    def quality_label(metric, value):
        if metric == "MSE":
            return "Good" if value < 100 else "Poor"
        elif metric == "PSNR (dB)":
            return "Good" if value > 30 else "Poor"
        elif metric == "SNR (dB)":
            return "Good" if value > 20 else "Poor"
        return "-"

    return [
        ["Mean", f"{orig_mean:.2f}", f"{mod_mean:.2f}", "-"],
        ["Std Dev", f"{orig_std:.2f}", f"{mod_std:.2f}", "-"],
        ["MSE", "-", f"{mse:.2f}", quality_label("MSE", mse)],
        ["PSNR (dB)", "-", f"{psnr:.2f}", quality_label("PSNR (dB)", psnr)],
        ["SNR (dB)", "-", f"{snr:.2f}", quality_label("SNR (dB)", snr)],
    ]


# --- Title ---
st.markdown(
    "<h2 style='text-align:center; margin-bottom:0;'>Image Analysis</h2>",
    unsafe_allow_html=True,
)

# --- File Upload ---
uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file:
    original_image = Image.open(io.BytesIO(uploaded_file.read()))
    if original_image.mode not in ('RGB', 'L'):
        original_image = original_image.convert('RGB')

    # --- Crop Section ---
    enable_crop = st.checkbox("✂️ Enable Image Cropping", value=False)
    
    if enable_crop:
        st.info("👇 Drag the box to select the area you want to crop")
        cropped_img = st_cropper(original_image, realtime_update=True, box_color='#0080FF', aspect_ratio=None)
        if st.button("✅ Apply Crop"):
            original_image = cropped_img
            st.success("Crop applied! The cropped image is now your working image.")
            st.rerun()

    original_gray = np.array(original_image.convert('L'))

    # --- Dropdowns: hidden at top so they trigger rerun, placed visually later ---
    sel_col1, sel_col2, sel_col3 = st.columns([1, 1, 1])
    with sel_col2:
        noise_choice = st.selectbox("Noise Type", list(NOISE_OPTIONS.keys()), label_visibility="collapsed")
    with sel_col3:
        filter_choice = st.selectbox("Filter Type", list(FILTER_OPTIONS.keys()), label_visibility="collapsed")

    # --- Apply noise ---
    if NOISE_OPTIONS[noise_choice] is not None:
        noisy_image = NOISE_OPTIONS[noise_choice](original_image)
    else:
        noisy_image = original_image.copy()

    # --- Apply filter on noisy image ---
    if FILTER_OPTIONS[filter_choice] is not None:
        filtered_image = FILTER_OPTIONS[filter_choice](noisy_image)
    else:
        filtered_image = noisy_image.copy()

    noisy_gray = np.array(noisy_image.convert('L'))
    filtered_gray = np.array(filtered_image.convert('L'))

    # --- Row 1: Histograms ---
    hist_col1, hist_col2, hist_col3 = st.columns(3)
    with hist_col1:
        fig1 = create_histogram(original_gray, "Original Image Histogram")
        st.pyplot(fig1)
        plt.close(fig1)
    with hist_col2:
        fig2 = create_histogram(noisy_gray, "Noisy Image Histogram")
        st.pyplot(fig2)
        plt.close(fig2)
    with hist_col3:
        fig3 = create_histogram(filtered_gray, "Filtered Image Histogram")
        st.pyplot(fig3)
        plt.close(fig3)

    # --- Row 2: Images ---
    img_col1, img_col2, img_col3 = st.columns(3)
    with img_col1:
        st.image(original_image, use_container_width=True)
        st.markdown("<p style='text-align:center;'><b>Original Image</b></p>", unsafe_allow_html=True)
    with img_col2:
        st.image(noisy_image, use_container_width=True)
        st.markdown("<p style='text-align:center;'><b>Noisy Image</b></p>", unsafe_allow_html=True)
    with img_col3:
        st.image(filtered_image, use_container_width=True)
        st.markdown("<p style='text-align:center;'><b>Filtered Image</b></p>", unsafe_allow_html=True)

    # --- Row 3: Metrics Table (centered) ---
    metrics = compute_metrics(original_gray, filtered_gray)
    tbl_pad1, tbl_center, tbl_pad2 = st.columns([1, 2, 1])
    with tbl_center:
        fig_table = create_metrics_table(metrics)
        st.pyplot(fig_table)
        plt.close(fig_table)

    # --- Download ---
    buf = io.BytesIO()
    filtered_image.save(buf, format="PNG")
    st.download_button("💾 Download Filtered Image", data=buf.getvalue(),
                       file_name="filtered_image.png", mime="image/png")

else:
    st.info("👆 Upload an image to begin analysis.")
