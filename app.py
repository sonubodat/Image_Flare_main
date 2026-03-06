import streamlit as st
from PIL import Image, ImageOps
import io
import time
from streamlit_cropper import st_cropper

# Import all our logic functions from the src package
from src import enhancements, noise, denoise, filters, analysis, utils

# --- Page Configuration ---
st.set_page_config(
    page_title="Image Flare",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Custom CSS for compact layout ---
st.markdown("""
    <style>
    /* Reduce padding and margins */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 0rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    
    /* Reduce spacing between elements */
    .element-container {
        margin-bottom: 0.5rem;
    }
    
    /* Make buttons more compact */
    .stButton > button {
        padding: 0.25rem 0.5rem;
        font-size: 0.85rem;
        height: auto;
        min-height: 2rem;
    }
    
    /* Reduce column gap */
    [data-testid="column"] {
        padding: 0.25rem;
    }
    
    /* Compact file uploader */
    [data-testid="stFileUploader"] {
        padding: 0.5rem;
    }
    
    /* Reduce divider spacing */
    hr {
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
    }
    
    /* Compact title */
    h1 {
        margin-bottom: 0;
        padding-bottom: 0;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Constants for Validation ---
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_FILE_TYPES = ["jpg", "jpeg", "png", "bmp"]

# --- Session State Initialization ---
if 'original_image' not in st.session_state:
    st.session_state.original_image = None
    st.session_state.processed_image = None
    st.session_state.history = []
    st.session_state.history_index = -1
    st.session_state.error_message = None
    st.session_state.show_tutorial = False
    st.session_state.operation_history = []
    st.session_state.last_operation = "No operations yet"

def add_to_history(image, operation_name="Unknown"):
    """Adds a new image state to the history for undo/redo."""
    if st.session_state.history_index < len(st.session_state.history) - 1:
        st.session_state.history = st.session_state.history[:st.session_state.history_index + 1]
        st.session_state.operation_history = st.session_state.operation_history[:st.session_state.history_index + 1]
    st.session_state.history.append(image.copy())
    st.session_state.operation_history.append(operation_name)
    st.session_state.history_index += 1
    st.session_state.last_operation = operation_name

def apply_operation(operation_func, operation_name=None, **kwargs):
    """Generic function to apply an operation with error handling."""
    if st.session_state.processed_image:
        try:
            with st.spinner("Processing..."):
                st.session_state.error_message = None
                new_image = operation_func(st.session_state.processed_image, **kwargs)
                st.session_state.processed_image = new_image
                
                # Get operation name from function name if not provided
                if operation_name is None:
                    operation_name = operation_func.__name__.replace('_', ' ').title()
                
                add_to_history(st.session_state.processed_image, operation_name)
                st.toast("Operation successful!", icon="✅")
                st.rerun()
        except Exception as e:
            st.session_state.error_message = f"Error: {e}"
            st.rerun()

# --- Header with Tutorial Access ---
header_col1, header_col2 = st.columns([4, 1])
with header_col1:
    st.title("✨ Image Flare")
    st.text("Enhance and transform your images with ease")

with header_col2:
    if st.button("🎥 Tutorial", help="Watch tutorial video"):
        st.session_state.show_tutorial = not st.session_state.show_tutorial
        st.rerun()

# --- Tutorial Screenshots ---
# --- Tutorial Screenshots with Descriptions ---
if st.session_state.get('show_tutorial', False):
    with st.expander("📸 Quick Tutorial (Step-by-Step)", expanded=True):
        screenshots = [
            {
                "caption": "Step 1: Upload your image",
                "img": "assets/step1_upload.png",
                "desc": "Click the **Upload** area and select your image (JPG, PNG, BMP up to 200MB). Once uploaded, it will appear in both 'Original' and 'Processed' sections side by side, so you can work non-destructively and always compare before/after results."
            },
            {
                "caption": "Step 2: Apply filters & enhancements",
                "img": "assets/step2_filters.png",
                "desc": "Use the **Noise, Denoise, Filters, and Quick Enhancements** options on the right panel to transform your image. Add different noise types (Gaussian, Salt & Pepper, Poisson, etc.), remove noise, sharpen details, and adjust brightness, contrast, and sharpness in real-time."
            },
            {
                "caption": "Step 3: Compare results side-by-side",
                "img": "assets/step3_compare.png",
                "desc": "Switch to **Live Test Mode** to preview operations before applying them. Select an operation type and filter, then compare the results with the original image without committing the changes.",
            },
            {
                "caption": "Step 4: Save your processed image",
                "img": "assets/step4_save.png",
                "desc": "Once satisfied with your edits, hit the **Save** button to download the processed image as a high-quality PNG file. Your original image remains untouched, so you can always re-upload and try new edits."
            }
        ]

        if 'tutorial_index' not in st.session_state:
            st.session_state.tutorial_index = 0

        current = screenshots[st.session_state.tutorial_index]

        # Two-column layout: image left, description right
        img_col, text_col = st.columns([3, 2])
        with img_col:
            st.image(current["img"], caption=current["caption"], width=500)
        with text_col:
            st.markdown(f"### {current['caption']}")
            st.markdown(current["desc"])

        # Navigation controls
        nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])
        with nav_col1:
            if st.button("⬅ Prev", disabled=st.session_state.tutorial_index == 0):
                st.session_state.tutorial_index -= 1
                st.rerun()

        with nav_col3:
            if st.button("Next ➡", disabled=st.session_state.tutorial_index == len(screenshots) - 1):
                st.session_state.tutorial_index += 1
                st.rerun()

        st.markdown(f"**{st.session_state.tutorial_index+1}/{len(screenshots)}**")

        if st.button("✅ Got it!", key="hide_tutorial", use_container_width=True):
            st.session_state.show_tutorial = False
            st.session_state.tutorial_index = 0
            st.rerun()

# --- File Upload ---
uploaded_file = st.file_uploader(
    "📁 Upload an Image",
    type=ALLOWED_FILE_TYPES,
    help=f"Supported: {', '.join(ALLOWED_FILE_TYPES).upper()} | Max: {MAX_FILE_SIZE // (1024*1024)}MB"
)

if uploaded_file:
    if uploaded_file.size > MAX_FILE_SIZE:
        st.error(f"File size exceeds {MAX_FILE_SIZE // (1024*1024)}MB limit.")
    else:
        if st.session_state.get('uploaded_file_name') != uploaded_file.name:
            st.session_state.uploaded_file_name = uploaded_file.name
            image = Image.open(io.BytesIO(uploaded_file.read()))
            st.session_state.original_image = image.copy()
            st.session_state.processed_image = image.copy()
            st.session_state.history = [image.copy()]
            st.session_state.operation_history = ["Image Uploaded"]
            st.session_state.history_index = 0
            st.session_state.last_operation = "Image Uploaded"
            st.session_state.error_message = None
            st.rerun()

# Error display
if st.session_state.get("error_message"):
    st.error(st.session_state.error_message, icon="🚨")

if st.session_state.original_image is None:
    # Welcome screen
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.info("👆 Upload an image above to start processing!")
        st.markdown("""
        **✨ Features:**
        - 🔊 Add/Remove noise (Gaussian, Salt & Pepper, etc.)
        - 🔧 Apply filters (Linear, Non-linear, Frequency)
        - 🎨 Enhance brightness, contrast, sharpness
        - 📊 Real-time analysis and comparison
        - ↩️ Undo/Redo with full history
        """)
else:
    # --- Control Buttons ---
    ctrl_cols = st.columns([1, 1, 1, 1, 1, 1.3, 1.2, 1, 5])
    
    can_undo = st.session_state.history_index > 0
    can_redo = st.session_state.history_index < len(st.session_state.history) - 1
    
    if ctrl_cols[0].button("↩️ Undo", disabled=not can_undo, use_container_width=True):
        st.session_state.history_index -= 1
        st.session_state.processed_image = st.session_state.history[st.session_state.history_index]
        st.session_state.last_operation = st.session_state.operation_history[st.session_state.history_index]
        st.session_state.error_message = None
        st.rerun()
    
    if ctrl_cols[1].button("↪️ Redo", disabled=not can_redo, use_container_width=True):
        st.session_state.history_index += 1
        st.session_state.processed_image = st.session_state.history[st.session_state.history_index]
        st.session_state.last_operation = st.session_state.operation_history[st.session_state.history_index]
        st.session_state.error_message = None
        st.rerun()
    
    if ctrl_cols[2].button("🔄 Reset", use_container_width=True):
        st.session_state.processed_image = st.session_state.original_image.copy()
        
        st.session_state.error_message = None
        st.rerun()
    
    if ctrl_cols[3].button("⚫ Grayscale", use_container_width=True):
        apply_operation(ImageOps.grayscale, "Grayscale Conversion")
    
    # Download button
    buf = io.BytesIO()
    st.session_state.processed_image.save(buf, format="PNG")
    byte_im = buf.getvalue()
    ctrl_cols[4].download_button("💾 Save", data=byte_im, file_name="processed_image.png", mime="image/png", use_container_width=True, key="save_processed")
    
    # Screenshot comparison button
    # Always get the latest operation name (either edited or current)
    operation_text = st.session_state.get('editable_operation_name', st.session_state.last_operation)
    comparison_img = utils.create_comparison_image(
        st.session_state.original_image, 
        st.session_state.processed_image,
        add_labels=True,
        add_footer=True,
        operation_name=operation_text
    )
    buf_comparison = io.BytesIO()
    comparison_img.save(buf_comparison, format="PNG")
    byte_comparison = buf_comparison.getvalue()
    
    # Generate filename from operation name (sanitize for valid filename)
    safe_filename = "".join(c if c.isalnum() or c in (' ', '_', '-') else '_' for c in operation_text)
    safe_filename = safe_filename.replace(' ', '_')
    screenshot_filename = f"{safe_filename}.png"
    
    ctrl_cols[5].download_button("📸 Screenshot", data=byte_comparison, file_name=screenshot_filename, mime="image/png", use_container_width=True, help="Save side-by-side comparison", key="save_screenshot")
    
    # Quick analysis buttons
    if ctrl_cols[6].button("📊 Histogram", use_container_width=True):
        with st.expander("📊 Histogram Comparison", expanded=True):
            fig = analysis.create_histogram_comparison(st.session_state.original_image, st.session_state.processed_image)
            st.pyplot(fig)
    
    # Crop button
    if ctrl_cols[7].button("✂️ Crop", use_container_width=True):
        st.session_state.show_crop = not st.session_state.get('show_crop', False)
        st.rerun()
    
    # Crop interface
    if st.session_state.get('show_crop', False):
        with st.expander("✂️ Crop Image", expanded=True):
            st.info("👇 Drag the box to select the area you want to crop")
            cropped_img = st_cropper(st.session_state.processed_image, realtime_update=True, box_color='#0080FF', aspect_ratio=None)
            if st.button("✅ Apply Crop", key="apply_crop_main"):
                st.session_state.processed_image = cropped_img
                add_to_history(st.session_state.processed_image, "Image Cropped")
                st.session_state.show_crop = False
                st.toast("Crop applied!", icon="✅")
                st.rerun()
    
    # if ctrl_cols[6].button("📈 Metrics", use_container_width=True):
    #     with st.expander("📈 Quality Metrics", expanded=True):
    #         fig = analysis.create_statistical_table(st.session_state.original_image, st.session_state.processed_image)
    #         st.pyplot(fig)

    # --- Main Layout: Images and Operations ---
    st.markdown("---")
    left_col, right_col = st.columns([1, 1])
    
    with left_col:
        st.subheader("🖼️ Images")
        img_cols = st.columns(2)
        with img_cols[0]:
            st.markdown("**Original**")
            st.image(st.session_state.original_image, use_container_width=True)
        with img_cols[1]:
            st.markdown("**Processed**")
            st.image(st.session_state.processed_image, use_container_width=True)
            
            # Operation History Display
            # Editable operation name for screenshot - always sync with latest operation
            if 'last_operation_stored' not in st.session_state or st.session_state.get('last_operation_stored') != st.session_state.last_operation:
                # Operation changed - update the editable name with the latest operation
                st.session_state.editable_operation_name = st.session_state.last_operation
                st.session_state.last_operation_stored = st.session_state.last_operation
            
            st.text_input(
                "📝 Operation Name (editable for screenshot)",
                value=st.session_state.get('editable_operation_name', st.session_state.last_operation),
                key="operation_name_input",
                help="Edit this text to customize what appears in the screenshot",
                on_change=lambda: st.session_state.update({'editable_operation_name': st.session_state.operation_name_input})
            )
            
            # Show full operation history in expander
            if len(st.session_state.operation_history) > 1:
                with st.expander("📋 Full Operation History", expanded=False):
                    for i, op in enumerate(reversed(st.session_state.operation_history)):
                        if i == 0:
                            st.write(f"**{len(st.session_state.operation_history) - i}. {op}** ← Current")
                        else:
                            st.write(f"{len(st.session_state.operation_history) - i}. {op}")
        
        # Quick Enhancements
        st.markdown("**🎨 Quick Enhancements**")
        enh_cols = st.columns(4)
        
        with enh_cols[0]:
            brightness = st.slider("☀️ Brightness", 0.1, 3.0, 1.0, key="bright", help="Brightness")
        with enh_cols[1]:
            contrast = st.slider("🔳 Contrast", 0.1, 3.0, 1.0, key="contrast", help="Contrast")
        with enh_cols[2]:
            sharpness = st.slider("🔪 Sharpness", 0.0, 5.0, 1.0, key="sharp", help="Sharpness")
        with enh_cols[3]:
            blur_radius = st.slider("🌀 Blur", 0.0, 10.0, 0.0, key="blur", help="Blur")
        
        if st.button("✨ Apply All Enhancements", use_container_width=True):
            try:
                with st.spinner("Applying enhancements..."):
                    st.session_state.error_message = None
                    temp_image = st.session_state.processed_image
                    if brightness != 1.0: temp_image = enhancements.adjust_brightness(temp_image, brightness)
                    if contrast != 1.0: temp_image = enhancements.adjust_contrast(temp_image, contrast)
                    if sharpness != 1.0: temp_image = enhancements.adjust_sharpness(temp_image, sharpness)
                    if blur_radius > 0.0: temp_image = enhancements.apply_blur(temp_image, blur_radius)
                    st.session_state.processed_image = temp_image
                    add_to_history(st.session_state.processed_image)
                    st.toast("Enhancements applied!", icon="✅")
                    st.rerun()
            except Exception as e:
                st.session_state.error_message = f"Enhancement error: {e}"
                st.rerun()
        
        # Resize Section
        st.markdown("**📐 Resize Image**")
        resize_cols = st.columns([1, 1, 1])
        with resize_cols[0]:
            width = st.number_input("Width", value=st.session_state.processed_image.width, min_value=1, key="width")
        with resize_cols[1]:
            height = st.number_input("Height", value=st.session_state.processed_image.height, min_value=1, key="height")
        with resize_cols[2]:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("📐 Apply", use_container_width=True):
                apply_operation(enhancements.resize_image, width=width, height=height)
    
    with right_col:
        st.subheader("🔧 Operations")
        
        # Main Operation Tabs
        tab1, tab2, tab3, tab4 = st.tabs(["🔊 Noise", "🧹 Denoise", "🔧 Filters", "🧪 Live Test"])
        
        with tab1:
            st.markdown("**Add Noise Types**")
            noise_cols = st.columns(3)
            noise_ops = ["Gaussian", "Rayleigh", "Gamma", "Exponential", "Uniform", "Poisson", "Salt & Pepper"]
            
            for i, op in enumerate(noise_ops):
                col_idx = i % 3
                with noise_cols[col_idx]:
                    if st.button(f"{op}", key=f"add_noise_{op}", use_container_width=True):
                        apply_operation(getattr(noise, f"add_{op.lower().replace(' & ', '_and_')}_noise"))
        
        with tab2:
            st.markdown("**Remove Noise Types**")
            denoise_cols = st.columns(3)
            denoise_ops = ["Gaussian", "Rayleigh", "Gamma", "Exponential", "Uniform", "Poisson", "Salt & Pepper"]
            
            for i, op in enumerate(denoise_ops):
                col_idx = i % 3
                with denoise_cols[col_idx]:
                    if st.button(f"{op}", key=f"remove_noise_{op}", use_container_width=True):
                        apply_operation(getattr(denoise, f"remove_{op.lower().replace(' & ', '_and_')}_noise"))
        
        with tab3:
            # Filter sub-tabs
            filter_tab1, filter_tab2, filter_tab3 = st.tabs(["Linear", "Non-Linear", "Frequency"])
            
            with filter_tab1:
                linear_cols = st.columns(2)
                linear_filters = ["Arithmetic", "Geometric", "Harmonic", "Contraharmonic"]
                for i, f in enumerate(linear_filters):
                    col_idx = i % 2
                    with linear_cols[col_idx]:
                        if st.button(f, key=f"linear_filter_{f}", use_container_width=True):
                            apply_operation(getattr(filters, f"apply_{f.lower()}_filter"))
            
            with filter_tab2:
                nonlinear_cols = st.columns(2)
                nonlinear_filters = ["Median", "Min", "Max", "Midpoint", "Alpha Trimmed Mean", "Adaptive"]
                for i, f in enumerate(nonlinear_filters):
                    col_idx = i % 2
                    with nonlinear_cols[col_idx]:
                        if st.button(f, key=f"nonlinear_filter_{f}", use_container_width=True):
                            apply_operation(getattr(filters, f"apply_{f.replace(' ', '_').lower()}_filter"))
            
            with filter_tab3:
                freq_cols = st.columns(2)
                freq_filters = ["Bandpass", "Bandreject", "Wiener", "Kalman"]
                for i, f in enumerate(freq_filters):
                    col_idx = i % 2
                    with freq_cols[col_idx]:
                        if st.button(f, key=f"freq_filter_{f}", use_container_width=True):
                            apply_operation(getattr(filters, f"apply_{f.lower()}_filter"))
        
        with tab4:
            st.markdown("**🧪 Live Preview (No Changes to Main Image)**")
            st.info("Test operations before applying them")
            
            # Operation selection
            test_cols = st.columns(2)
            with test_cols[0]:
                all_noise_ops = [f"Add {op} Noise" for op in ["Gaussian", "Rayleigh", "Gamma", "Exponential", "Uniform", "Poisson", "Salt & Pepper"]]
                all_denoise_ops = [f"Remove {op} Noise" for op in ["Gaussian", "Rayleigh", "Gamma", "Exponential", "Uniform", "Poisson", "Salt & Pepper"]]
                
                operation_type = st.selectbox(
                    "Operation Type",
                    options=["None"] + all_noise_ops + all_denoise_ops,
                    key="live_operation"
                )
            
            with test_cols[1]:
                all_filters = [
                    "Arithmetic", "Geometric", "Harmonic", "Contraharmonic", "Median", "Min", "Max", 
                    "Midpoint", "Alpha Trimmed Mean", "Adaptive", "Bandpass", "Bandreject", "Wiener", "Kalman"
                ]
                
                filter_type = st.selectbox(
                    "Filter Type",
                    options=["None"] + all_filters,
                    key="live_filter"
                )
            
            # Live Preview Images
            st.markdown("**Preview Results:**")
            preview_cols = st.columns(3)
            
            with preview_cols[0]:
                st.markdown("*Original*")
                st.image(st.session_state.original_image, use_container_width=True)
            
            with preview_cols[1]:
                # Apply selected operation
                test_image = st.session_state.original_image
                operation_label = "Original"
                
                if operation_type != "None":
                    operation_label = operation_type
                    try:
                        if operation_type.startswith("Add"):
                            op_name = operation_type.replace("Add ", "").replace(" Noise", "")
                            func_name = f"add_{op_name.lower().replace(' & ', '_and_')}_noise"
                            op_func = getattr(noise, func_name)
                            test_image = op_func(st.session_state.original_image)
                        elif operation_type.startswith("Remove"):
                            op_name = operation_type.replace("Remove ", "").replace(" Noise", "")
                            func_name = f"remove_{op_name.lower().replace(' & ', '_and_')}_noise"
                            op_func = getattr(denoise, func_name)
                            test_image = op_func(st.session_state.original_image)
                    except:
                        operation_label = "Error in Operation"
                
                st.markdown(f"*{operation_label}*")
                st.image(test_image, use_container_width=True)
            
            with preview_cols[2]:
                # Apply selected filter
                final_image = test_image
                filter_label = "No Filter"
                
                if filter_type != "None":
                    filter_label = f"{filter_type} Filter"
                    try:
                        func_name = f"apply_{filter_type.replace(' ', '_').lower()}_filter"
                        filter_func = getattr(filters, func_name)
                        final_image = filter_func(test_image)
                    except:
                        filter_label = "Error in Filter"
                
                st.markdown(f"*{filter_label}*")
                st.image(final_image, use_container_width=True)