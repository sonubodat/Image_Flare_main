from PIL import ImageEnhance, ImageFilter

def adjust_brightness(image, factor):
    """
    Adjust the brightness of an image.
    factor > 1.0 makes the image brighter, < 1.0 darker.
    """
    enhancer = ImageEnhance.Brightness(image)
    return enhancer.enhance(factor)

def adjust_contrast(image, factor):
    """
    Adjust the contrast of an image.
    factor > 1.0 increases contrast, < 1.0 decreases it.
    """
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(factor)

def adjust_sharpness(image, factor):
    """
    Adjust the sharpness of an image.
    factor > 1.0 increases sharpness, < 1.0 blurs it.
    """
    enhancer = ImageEnhance.Sharpness(image)
    return enhancer.enhance(factor)

def apply_blur(image, radius):
    """
    Apply a Gaussian blur to an image with a given radius.
    """
    return image.filter(ImageFilter.GaussianBlur(radius=radius))
def resize_image(image, width, height):
    """Resizes an image to the specified width and height."""
    return image.resize((width, height))