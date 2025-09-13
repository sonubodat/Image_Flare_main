import numpy as np
from .utils import pil_to_numpy, numpy_to_pil

def add_gaussian_noise(image):
    """Adds Gaussian noise to an image."""
    img_arr = pil_to_numpy(image)
    mean = 0
    std_dev = 25
    noise = np.random.normal(mean, std_dev, img_arr.shape)
    noisy_img = np.clip(img_arr + noise, 0, 255)
    return numpy_to_pil(noisy_img)

def add_rayleigh_noise(image):
    """Adds Rayleigh noise to an image."""
    img_arr = pil_to_numpy(image)
    scale = 25
    noise = np.random.rayleigh(scale, img_arr.shape)
    noisy_img = np.clip(img_arr + noise, 0, 255)
    return numpy_to_pil(noisy_img)

def add_gamma_noise(image):
    """Adds Gamma noise to an image."""
    img_arr = pil_to_numpy(image)
    shape = 2
    scale = 10  # Adjusted scale for better visibility
    noise = np.random.gamma(shape, scale, img_arr.shape)
    noisy_img = np.clip(img_arr + noise, 0, 255)
    return numpy_to_pil(noisy_img)

def add_exponential_noise(image):
    """Adds Exponential noise to an image."""
    img_arr = pil_to_numpy(image)
    scale = 25
    noise = np.random.exponential(scale, img_arr.shape)
    noisy_img = np.clip(img_arr + noise, 0, 255)
    return numpy_to_pil(noisy_img)

def add_uniform_noise(image):
    """Adds Uniform noise to an image."""
    img_arr = pil_to_numpy(image)
    noise = np.random.uniform(-50, 50, img_arr.shape)
    noisy_img = np.clip(img_arr + noise, 0, 255)
    return numpy_to_pil(noisy_img)

def add_poisson_noise(image):
    """Adds Poisson noise to an image."""
    img_arr = pil_to_numpy(image)
    noisy_img = np.random.poisson(img_arr).clip(0, 255)
    return numpy_to_pil(noisy_img)

def add_quantization_noise(image, levels=16):
    """Adds quantization noise to an image."""
    img_arr = pil_to_numpy(image)
    quantized_img = (img_arr // (256 // levels)) * (256 // levels)
    return numpy_to_pil(quantized_img)

def add_salt_and_pepper_noise(image, prob=0.05):
    """Adds Salt and Pepper noise to an image."""
    img_arr = pil_to_numpy(image)
    noisy_img = img_arr.copy()
    
    # Salt noise
    salt_mask = np.random.rand(*img_arr.shape[:2]) < (prob / 2)
    noisy_img[salt_mask] = 255
    
    # Pepper noise
    pepper_mask = np.random.rand(*img_arr.shape[:2]) < (prob / 2)
    noisy_img[pepper_mask] = 0
    
    return numpy_to_pil(noisy_img)