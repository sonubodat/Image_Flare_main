import numpy as np
import matplotlib.pyplot as plt
from .utils import pil_to_numpy

def create_histogram_comparison(original_image, modified_image):
    """
    Creates a matplotlib figure comparing the histograms of two images.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_alpha(0.0) # Transparent background

    # --- Axis and Text Color for Dark Mode ---
    text_color = 'white'
    grid_color = 'gray'

    # Original image histogram
    original_gray = original_image.convert("L")
    original_hist = np.array(original_gray.histogram())
    ax1.bar(range(256), original_hist, color='cyan', alpha=0.7)
    ax1.set_title("Original Image Histogram", color=text_color) # FIXED
    ax1.set_xlabel("Pixel Intensity", color=text_color)       # FIXED
    ax1.set_ylabel("Frequency", color=text_color)             # FIXED
    ax1.grid(True, alpha=0.3, color=grid_color)
    ax1.tick_params(axis='x', colors=text_color)              # FIXED
    ax1.tick_params(axis='y', colors=text_color)              # FIXED
    ax1.spines['bottom'].set_color(grid_color)                # FIXED (Optional)
    ax1.spines['top'].set_color(grid_color)                   # FIXED (Optional)
    ax1.spines['left'].set_color(grid_color)                  # FIXED (Optional)
    ax1.spines['right'].set_color(grid_color)                 # FIXED (Optional)


    # Modified image histogram
    modified_gray = modified_image.convert("L")
    modified_hist = np.array(modified_gray.histogram())
    ax2.bar(range(256), modified_hist, color='lime', alpha=0.7)
    ax2.set_title("Modified Image Histogram", color=text_color) # FIXED
    ax2.set_xlabel("Pixel Intensity", color=text_color)       # FIXED
    ax2.set_ylabel("Frequency", color=text_color)             # FIXED
    ax2.grid(True, alpha=0.3, color=grid_color)
    ax2.tick_params(axis='x', colors=text_color)              # FIXED
    ax2.tick_params(axis='y', colors=text_color)              # FIXED
    ax2.spines['bottom'].set_color(grid_color)                # FIXED (Optional)
    ax2.spines['top'].set_color(grid_color)                   # FIXED (Optional)
    ax2.spines['left'].set_color(grid_color)                  # FIXED (Optional)
    ax2.spines['right'].set_color(grid_color)                 # FIXED (Optional)

    plt.tight_layout()
    return fig

def create_statistical_table(original_image, modified_image):
    """
    Creates a matplotlib figure containing a table of image quality metrics.
    """
    original_array = pil_to_numpy(original_image.convert('L'))
    modified_array = pil_to_numpy(modified_image.convert('L'))

    # --- Calculate Metrics ---
    mse = np.mean((original_array.astype(np.float64) - modified_array.astype(np.float64)) ** 2)
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse)) if mse != 0 else float('inf')
    signal_power = np.mean(original_array.astype(np.float64) ** 2)
    noise = original_array.astype(np.float64) - modified_array.astype(np.float64)
    noise_power = np.mean(noise ** 2)
    snr = 10 * np.log10(signal_power / noise_power) if noise_power != 0 else float('inf')

    # --- Create Table ---
    fig, ax = plt.subplots(figsize=(8, 2))
    fig.patch.set_alpha(0.0) # Transparent background
    ax.axis('off')

    table_data = [
        ['Metric', 'Value', 'Quality Assessment'],
        ['Mean Squared Error (MSE)', f"{mse:.2f}", "Lower is better"],
        ['Peak SNR (PSNR / dB)', f"{psnr:.2f}", "Higher is better (>30 is good)"],
        ['Signal-to-Noise (SNR / dB)', f"{snr:.2f}", "Higher is better"]
    ]

    table = ax.table(cellText=table_data[1:],
                     colLabels=table_data[0],
                     loc='center',
                     cellLoc='center',
                     colWidths=[0.4, 0.2, 0.4])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style the cells for dark mode
    for (i, j), cell in table.get_celld().items():
        if i == 0: # Header row
            cell.set_facecolor('#333333')
            cell.set_text_props(weight='bold', color='white') # FIXED
        else: # Data rows
            cell.set_facecolor('none')
            cell.set_text_props(color='white') # FIXED

    plt.title("Image Quality Metrics (Compared to Original)", pad=20, color='white') # FIXED
    fig.tight_layout()
    return fig

def create_single_histogram(image, title):
    """
    Creates a matplotlib figure with a histogram for a single image.
    """
    # CHANGED: figsize adjusted for better visual balance (taller than before, but shorter than the last fix)
    fig, ax = plt.subplots(figsize=(6, 3)) 
    fig.patch.set_alpha(0.0)

    # ... (the rest of the function remains the same) ...

    text_color = 'white'
    grid_color = 'gray'

    gray_image = image.convert("L")
    hist = np.array(gray_image.histogram())
    ax.bar(range(256), hist, color='cyan', alpha=0.7)
    
    ax.set_title(title, color=text_color, fontsize=12)
    ax.set_xlabel("Pixel Intensity", color=text_color, fontsize=10)
    ax.set_ylabel("Frequency", color=text_color, fontsize=10)
    ax.grid(True, alpha=0.3, color=grid_color)
    ax.tick_params(axis='x', colors=text_color, labelsize=8)
    ax.tick_params(axis='y', colors=text_color, labelsize=8)
    
    plt.tight_layout(pad=0.5)
    return fig