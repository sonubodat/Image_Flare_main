import numpy as np
from PIL import Image

def pil_to_numpy(image):
    """Convert a PIL Image to a NumPy array."""
    return np.array(image)

def numpy_to_pil(array):
    """Convert a NumPy array to a PIL Image."""
    # Ensure the array is in the correct data type (unsigned 8-bit integer)
    return Image.fromarray(array.astype(np.uint8))

def resize_image_aspect_ratio(image, max_size=(600, 600)):
    """
    Resize a PIL image to fit within a max_size box while
    maintaining its aspect ratio.
    """
    # No need to resize if it's already small enough
    if image.width <= max_size[0] and image.height <= max_size[1]:
        return image

    ratio = min(max_size[0] / image.width, max_size[1] / image.height)
    new_size = (int(image.width * ratio), int(image.height * ratio))
    
    return image.resize(new_size, Image.Resampling.LANCZOS)