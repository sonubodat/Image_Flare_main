import numpy as np
import cv2
from skimage.restoration import denoise_bilateral
from scipy.stats import trim_mean
from scipy.ndimage import generic_filter
from .utils import pil_to_numpy, numpy_to_pil

# --- Linear Filters ---

def apply_arithmetic_filter(image, kernel_size=(3, 3)):
    """Applies an arithmetic mean filter."""
    img_arr = pil_to_numpy(image)
    filtered_img = cv2.blur(img_arr, kernel_size)
    return numpy_to_pil(filtered_img)

def apply_geometric_filter(image, kernel_size=(3, 3)):
    """Applies a geometric mean filter."""
    img_arr = pil_to_numpy(image).astype(np.float64)
    # Add 1 to avoid log(0) issues
    img_arr += 1
    
    # Apply filter by taking the exp of the mean of the logs
    kernel = np.ones(kernel_size) / (kernel_size[0] * kernel_size[1])
    log_img = np.log(img_arr)
    
    filtered_log_img = cv2.filter2D(log_img, -1, kernel)
    filtered_img = np.exp(filtered_log_img) - 1
    
    return numpy_to_pil(np.clip(filtered_img, 0, 255))

def apply_harmonic_filter(image, kernel_size=(3, 3)):
    """Applies a harmonic mean filter."""
    img_arr = pil_to_numpy(image).astype(np.float64) + 1e-8
    
    kernel = np.ones(kernel_size)
    inv_img = 1 / img_arr
    sum_inv_img = cv2.filter2D(inv_img, -1, kernel)
    
    filtered_img = (kernel_size[0] * kernel_size[1]) / sum_inv_img
    return numpy_to_pil(np.clip(filtered_img, 0, 255))

def apply_contraharmonic_filter(image, kernel_size=(3, 3), order=1.5):
    """Applies a contraharmonic mean filter."""
    img_arr = pil_to_numpy(image).astype(np.float64)
    
    numerator = np.power(img_arr, order + 1)
    denominator = np.power(img_arr, order) + 1e-8
    
    kernel = np.ones(kernel_size)
    
    filtered_numerator = cv2.filter2D(numerator, -1, kernel)
    filtered_denominator = cv2.filter2D(denominator, -1, kernel)
    
    filtered_img = filtered_numerator / filtered_denominator
    return numpy_to_pil(np.clip(filtered_img, 0, 255))

# --- Non-Linear Filters ---

def apply_median_filter(image, ksize=3):
    """Applies a median filter."""
    img_arr = pil_to_numpy(image)
    filtered_img = cv2.medianBlur(img_arr, ksize)
    return numpy_to_pil(filtered_img)

def apply_min_filter(image, ksize=3):
    """Applies a min filter using erosion."""
    img_arr = pil_to_numpy(image)
    kernel = np.ones((ksize, ksize), np.uint8)
    filtered_img = cv2.erode(img_arr, kernel)
    return numpy_to_pil(filtered_img)

def apply_max_filter(image, ksize=3):
    """Applies a max filter using dilation."""
    img_arr = pil_to_numpy(image)
    kernel = np.ones((ksize, ksize), np.uint8)
    filtered_img = cv2.dilate(img_arr, kernel)
    return numpy_to_pil(filtered_img)

def apply_midpoint_filter(image, ksize=3):
    """Applies a midpoint filter."""
    img_arr = pil_to_numpy(image).astype(np.float32)
    kernel = np.ones((ksize, ksize), np.uint8)
    min_img = cv2.erode(img_arr, kernel)
    max_img = cv2.dilate(img_arr, kernel)
    midpoint_img = (min_img + max_img) / 2
    return numpy_to_pil(np.clip(midpoint_img, 0, 255))

def apply_alpha_trimmed_mean_filter(image, kernel_size=3, d=2):
    """Applies an alpha-trimmed mean filter."""
    img_arr = pil_to_numpy(image)
    
    # Proportion to trim from each end
    trim_proportion = d / (kernel_size * kernel_size)
    
    # Define a function that computes the trimmed mean for a window
    def trimmed_mean_func(window):
        return trim_mean(window, proportiontocut=trim_proportion)

    # Apply the generic filter to each channel
    if img_arr.ndim == 3:
        filtered_img = np.zeros_like(img_arr)
        for i in range(img_arr.shape[2]):
            filtered_img[:, :, i] = generic_filter(
                img_arr[:, :, i], 
                trimmed_mean_func, 
                size=kernel_size
            )
    else:
        filtered_img = generic_filter(img_arr, trimmed_mean_func, size=kernel_size)
        
    return numpy_to_pil(filtered_img)

def apply_adaptive_filter(image):
    """Applies an adaptive bilateral filter."""
    img_arr = pil_to_numpy(image)

    # Check if the image is multichannel (color) or grayscale
    is_multichannel = img_arr.ndim == 3

    # Try both old and new API versions of denoise_bilateral
    try:
        # Try new version (scikit-image >= 0.19)
        filtered_img = denoise_bilateral(
            img_arr,
            sigma_color=0.05,
            sigma_spatial=15,
            channel_axis=-1 if is_multichannel else None
        )
    except TypeError:
        # Fall back to old version (scikit-image < 0.19)
        filtered_img = denoise_bilateral(
            img_arr,
            sigma_color=0.05,
            sigma_spatial=15,
            multichannel=is_multichannel
        )
    return numpy_to_pil((filtered_img * 255))
# --- Frequency Filters ---
# Note: These are simplified implementations for demonstration.

def _apply_freq_filter_mask(image, mask):
    """Helper function to apply a frequency domain mask."""
    img_arr = pil_to_numpy(image)
    
    def apply_mask_to_channel(channel):
        f_transform = np.fft.fft2(channel)
        f_transform_shifted = np.fft.fftshift(f_transform)
        
        f_transform_shifted_filtered = f_transform_shifted * mask
        
        f_transform_filtered = np.fft.ifftshift(f_transform_shifted_filtered)
        img_filtered = np.fft.ifft2(f_transform_filtered)
        return np.abs(img_filtered)

    if img_arr.ndim == 3:
        filtered_channels = []
        for i in range(img_arr.shape[2]):
            filtered_channels.append(apply_mask_to_channel(img_arr[:, :, i]))
        img_filtered = np.stack(filtered_channels, axis=-1)
    else:
        img_filtered = apply_mask_to_channel(img_arr)

    # Normalize and return
    img_filtered = (255 * (img_filtered - np.min(img_filtered)) / (np.max(img_filtered) - np.min(img_filtered)))
    return numpy_to_pil(img_filtered)

def apply_bandpass_filter(image, radius=30, width=20):
    """Applies a bandpass filter."""
    img_arr = pil_to_numpy(image)
    rows, cols = img_arr.shape[:2]
    crow, ccol = rows // 2, cols // 2
    
    # Create a mask with a circular ring
    mask = np.zeros((rows, cols), np.uint8)
    cv2.circle(mask, (ccol, crow), radius, 1, -1)
    cv2.circle(mask, (ccol, crow), radius - width, 0, -1)
    
    return _apply_freq_filter_mask(image, mask)

def apply_bandreject_filter(image, radius=30, width=20):
    """Applies a bandreject filter."""
    img_arr = pil_to_numpy(image)
    rows, cols = img_arr.shape[:2]
    crow, ccol = rows // 2, cols // 2
    
    # Create an inverse mask of the bandpass
    mask = np.ones((rows, cols), np.uint8)
    cv2.circle(mask, (ccol, crow), radius, 0, -1)
    cv2.circle(mask, (ccol, crow), radius - width, 1, -1)

    return _apply_freq_filter_mask(image, mask)

def apply_wiener_filter(image):
    """Applies a Wiener filter (simplified)."""
    # This is a conceptual simplification. Real Wiener filtering is more complex.
    img_arr = pil_to_numpy(image)
    # Using a simple sharpening kernel as a placeholder for the filter logic
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    filtered_img = cv2.filter2D(img_arr, -1, kernel)
    return numpy_to_pil(filtered_img)

def apply_kalman_filter(image):
    """Applies a Kalman filter (simplified)."""
    # This is a conceptual simplification. Real Kalman is for time-series data.
    img_arr = pil_to_numpy(image)
    # Applying a simple blur as a placeholder for the filter logic
    filtered_img = cv2.GaussianBlur(img_arr, (5, 5), 0)
    return numpy_to_pil(filtered_img)