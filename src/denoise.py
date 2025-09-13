import numpy as np
import cv2
from PIL import Image
from skimage.restoration import denoise_wavelet, denoise_tv_chambolle
from .utils import pil_to_numpy, numpy_to_pil

def enhance_clarity(image):
    """A helper function to enhance image clarity using sharpening."""
    img_arr = pil_to_numpy(image)
    # Apply Unsharp Masking
    blurred = cv2.GaussianBlur(img_arr, (5, 5), 1.5)
    sharpened = cv2.addWeighted(img_arr, 1.5, blurred, -0.5, 0)
    return numpy_to_pil(sharpened)

def remove_gaussian_noise(image):
    """Removes Gaussian noise using Wavelet and TV Chambolle denoising."""
    img_arr = pil_to_numpy(image)
    wavelet_denoised = denoise_wavelet(img_arr, method='BayesShrink', mode='soft', channel_axis=-1, rescale_sigma=True)
    tv_denoised = denoise_tv_chambolle(wavelet_denoised, weight=0.1, channel_axis=-1)
    enhanced_img = enhance_clarity(numpy_to_pil((tv_denoised * 255)))
    return enhanced_img

def remove_rayleigh_noise(image):
    """Removes Rayleigh noise."""
    img_arr = pil_to_numpy(image)
    wavelet_denoised = denoise_wavelet(img_arr, method='BayesShrink', mode='soft', channel_axis=-1, rescale_sigma=True)
    sharpened_img = cv2.addWeighted((wavelet_denoised * 255).astype(np.uint8), 1.2, img_arr, -0.2, 0)
    enhanced_img = enhance_clarity(numpy_to_pil(sharpened_img))
    return enhanced_img

def remove_gamma_noise(image):
    """Removes Gamma noise using log transformation."""
    img_arr = pil_to_numpy(image)
    img_arr_log = np.log1p(img_arr / 255.0)
    wavelet_denoised = denoise_wavelet(img_arr_log, method='BayesShrink', mode='soft', channel_axis=-1, rescale_sigma=True)
    denoised_img = np.expm1(wavelet_denoised) * 255.0
    denoised_img = np.clip(denoised_img, 0, 255).astype(np.uint8)
    sharpened_img = cv2.addWeighted(denoised_img, 1.3, img_arr, -0.3, 0)
    enhanced_img = enhance_clarity(numpy_to_pil(sharpened_img))
    return enhanced_img

def remove_exponential_noise(image):
    """Removes Exponential noise."""
    img_arr = pil_to_numpy(image).astype(np.float32) / 255.0
    img_arr_log = np.log1p(img_arr)
    wavelet_denoised = denoise_wavelet(img_arr_log, method='BayesShrink', mode='soft', channel_axis=-1, rescale_sigma=True)
    denoised_img = np.expm1(wavelet_denoised)
    denoised_img = np.clip(denoised_img, 0, 1) * 255.0
    enhanced_img = enhance_clarity(numpy_to_pil(denoised_img))
    return enhanced_img

def remove_uniform_noise(image):
    """Removes Uniform noise."""
    img_arr = pil_to_numpy(image)
    wavelet_denoised = denoise_wavelet(img_arr, method='BayesShrink', mode='soft', channel_axis=-1, rescale_sigma=True)
    sharpened_img = cv2.addWeighted((wavelet_denoised * 255).astype(np.uint8), 1.2, img_arr, -0.2, 0)
    enhanced_img = enhance_clarity(numpy_to_pil(sharpened_img))
    return enhanced_img

def remove_poisson_noise(image):
    """Removes Poisson noise."""
    img_arr = pil_to_numpy(image)
    wavelet_denoised = denoise_wavelet(img_arr, method='BayesShrink', mode='soft', channel_axis=-1, rescale_sigma=True)
    tv_denoised = denoise_tv_chambolle(wavelet_denoised, weight=0.1, channel_axis=-1)
    enhanced_img = enhance_clarity(numpy_to_pil((tv_denoised * 255)))
    return enhanced_img

def remove_quantization_noise(image):
    """Removes Quantization noise."""
    img_arr = pil_to_numpy(image)
    wavelet_denoised = denoise_wavelet(img_arr, method='BayesShrink', mode='soft', channel_axis=-1, rescale_sigma=True)
    sharpened_img = cv2.addWeighted((wavelet_denoised * 255).astype(np.uint8), 1.2, img_arr, -0.2, 0)
    enhanced_img = enhance_clarity(numpy_to_pil(sharpened_img))
    return enhanced_img

def remove_salt_and_pepper_noise(image):
    """Removes Salt and Pepper noise using a median filter."""
    img_arr = pil_to_numpy(image)
    median_filtered = cv2.medianBlur(img_arr, 5)
    wavelet_denoised = denoise_wavelet(median_filtered, method='BayesShrink', mode='soft', channel_axis=-1, rescale_sigma=True)
    enhanced_img = enhance_clarity(numpy_to_pil((wavelet_denoised * 255)))
    return enhanced_img