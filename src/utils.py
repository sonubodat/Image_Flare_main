import numpy as np
from PIL import Image

def pil_to_numpy(image):
    """Convert a PIL Image to a NumPy array."""
    # Convert to RGB if needed to ensure compatibility
    if image.mode not in ('RGB', 'L'):
        image = image.convert('RGB')
    # Ensure we return a contiguous array that OpenCV can work with
    return np.ascontiguousarray(np.array(image))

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

def create_comparison_image(original_image, processed_image, add_labels=True, add_footer=False, operation_name=""):
    """
    Create a side-by-side comparison image with optional labels and footer.
    
    Args:
        original_image: PIL Image (original)
        processed_image: PIL Image (processed)
        add_labels: Whether to add "Original" and "Processed" labels
        add_footer: Whether to add a footer with operation info
        operation_name: Name of the operation for footer text
        
    Returns:
        PIL Image containing side-by-side comparison
    """
    from PIL import ImageDraw, ImageFont
    
    # Ensure both images have the same height for better comparison
    max_height = max(original_image.height, processed_image.height)
    
    # Resize images to same height if needed
    if original_image.height != max_height:
        ratio = max_height / original_image.height
        new_width = int(original_image.width * ratio)
        original_image = original_image.resize((new_width, max_height), Image.Resampling.LANCZOS)
    
    if processed_image.height != max_height:
        ratio = max_height / processed_image.height
        new_width = int(processed_image.width * ratio)
        processed_image = processed_image.resize((new_width, max_height), Image.Resampling.LANCZOS)
    
    # Convert to RGB if needed
    if original_image.mode != 'RGB':
        original_image = original_image.convert('RGB')
    if processed_image.mode != 'RGB':
        processed_image = processed_image.convert('RGB')
    
    # Calculate dimensions
    padding = 40  # Space between images
    label_height = 60 if add_labels else 0
    footer_height = 80 if add_footer else 0
    
    total_width = original_image.width + processed_image.width + padding
    total_height = max_height + label_height + footer_height
    
    # Create new image with white background
    comparison = Image.new('RGB', (total_width, total_height), 'white')
    
    # Paste images
    comparison.paste(original_image, (0, label_height))
    comparison.paste(processed_image, (original_image.width + padding, label_height))
    
    # Add labels if requested
    if add_labels:
        draw = ImageDraw.Draw(comparison)
        try:
            # Try to use a nice font
            font = ImageFont.truetype("arial.ttf", 36)
        except:
            # Fall back to default font
            font = ImageFont.load_default()
        
        # Draw labels
        # Original label
        text = "Original"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_width = right - left
        text_height = bottom - top
        text_x = (original_image.width - text_width) // 2
        draw.text((text_x, (label_height - text_height) // 2), text, fill='black', font=font)
        
        # Processed label
        text = "Processed"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_width = right - left
        text_x = original_image.width + padding + (processed_image.width - text_width) // 2
        draw.text((text_x, (label_height - text_height) // 2), text, fill='black', font=font)
    
    # Add footer if requested
    if add_footer and operation_name:
        draw = ImageDraw.Draw(comparison)
        try:
            font_small = ImageFont.truetype("arial.ttf", 24)
        except:
            font_small = ImageFont.load_default()
        
        footer_text = operation_name
        left, top, right, bottom = draw.textbbox((0, 0), footer_text, font=font_small)
        text_width = right - left
        text_height = bottom - top
        text_x = (total_width - text_width) // 2
        text_y = total_height - footer_height + (footer_height - text_height) // 2
        
        # Draw background box for footer
        draw.rectangle([(0, total_height - footer_height), (total_width, total_height)], 
                      fill='lightblue')
        draw.text((text_x, text_y), footer_text, fill='black', font=font_small)
    
    return comparison