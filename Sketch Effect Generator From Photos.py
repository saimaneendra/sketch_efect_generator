import os
import io
import zipfile
import gc
import re
from PIL import Image, UnidentifiedImageError
import numpy as np
import cv2
import matplotlib.pyplot as plt
import torch
import ipywidgets as widgets
from IPython.display import display, clear_output
from google.colab import files
from diffusers import StableDiffusionPipeline

# ---------------------------------------------------------------
# Utility setup
# ---------------------------------------------------------------
output_dir = "sketch_outputs"
os.makedirs(output_dir, exist_ok=True)
image_cache = {}  # cache for generated prompts

def sanitize_filename(text):
    return re.sub(r'[^a-zA-Z0-9_\-]', '_', text)

# ---------------------------------------------------------------
# Load Stable Diffusion Model
# ---------------------------------------------------------------
def load_sd_model():
    model_id = "stabilityai/sd-turbo"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        print(f"Loading {model_id} on {device} ...")
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        pipe = pipe.to(device)
        print("✅ Model loaded.")
        return pipe, device
    except Exception as e:
        print(f"❌ Model load failed: {e}")
        return None, "cpu"

pipe, device = load_sd_model()

# ---------------------------------------------------------------
# Style Functions
# ---------------------------------------------------------------
def pencil_sketch(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    inv = cv2.bitwise_not(gray)
    blur = cv2.GaussianBlur(inv, (21, 21), 0)
    inv_blur = cv2.bitwise_not(blur)
    sketch = cv2.divide(gray, inv_blur, scale=256.0)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

def watercolor_effect(img_bgr):
    try:
        styl = cv2.stylization(img_bgr, sigma_s=60, sigma_r=0.6)
        smooth = cv2.bilateralFilter(styl, 9, 75, 75)
        return smooth
    except:
        return cv2.stylization(img_bgr, sigma_s=60, sigma_r=0.6)

def detail_enhance_effect(img_bgr):
    try:
        return cv2.detailEnhance(img_bgr, sigma_s=10, sigma_r=0.15)
    except:
        return img_bgr

STYLE_FUNCS = {
    "Pencil Sketch": pencil_sketch,
    "Watercolor": watercolor_effect,
    "Detail Enhance": detail_enhance_effect
}

# ---------------------------------------------------------------
# Display Utilities
# ---------------------------------------------------------------
def show_single_style(original_bgr, output_bgr, style):
    plt.figure(figsize=(14, 7))
    plt.subplot(1, 2, 1)
    plt.title("Original")
    plt.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title(style)
    plt.imshow(cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()

def show_all_styles(original_bgr):
    plt.figure(figsize=(14, 7))
    styles = list(STYLE_FUNCS.keys())
    plt.subplot(1, len(styles) + 1, 1)
    plt.title("Original")
    plt.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    for i, (name, func) in enumerate(STYLE_FUNCS.items()):
        try:
            out = func(original_bgr)
        except Exception:
            out = original_bgr
        plt.subplot(1, len(styles) + 1, i + 2)
        plt.title(name)
        plt.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        plt.axis("off")
    plt.show()

# ---------------------------------------------------------------
# Save Helper
# ---------------------------------------------------------------
def save_image_bgr(image_bgr, filename):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    cv2.imwrite(path, image_bgr)
    return path

# ---------------------------------------------------------------
# Text → Image Generation
# ---------------------------------------------------------------
def generate_image_from_prompt(prompt, status_label):
    if prompt in image_cache:
        status_label.value = "✅ Loaded cached image."
        return image_cache[prompt]

    if pipe is None:
        status_label.value = "❌ Model not available."
        return None

    try:
        status_label.value = "🧠 Generating image..."
        with torch.inference_mode():
            pil_img = pipe(prompt, num_inference_steps=12, guidance_scale=7.0).images[0]
        img = np.array(pil_img)[:, :, ::-1]
        image_cache[prompt] = img
        status_label.value = "✅ Generation complete."
        return img
    except torch.cuda.OutOfMemoryError:
        status_label.value = "⚠️ CUDA OOM — retrying on CPU..."
        torch.cuda.empty_cache()
        gc.collect()
        pipe.to("cpu")
        with torch.inference_mode():
            pil_img = pipe(prompt, num_inference_steps=12, guidance_scale=7.0).images[0]
        img = np.array(pil_img)[:, :, ::-1]
        image_cache[prompt] = img
        pipe.to("cuda") if torch.cuda.is_available() else None
        status_label.value = "✅ Generated on CPU."
        return img
    except Exception as e:
        status_label.value = f"❌ Generation failed: {e}"
        return None

# ---------------------------------------------------------------
# Widgets Setup
# ---------------------------------------------------------------
mode_dropdown = widgets.Dropdown(
    options=["Select mode", "Upload Image", "Text Prompt"],
    value="Select mode",
    description="Mode:"
)
status_label = widgets.Label(value="Select mode to begin.")
ui_container = widgets.VBox([])
output_area = widgets.Output(layout={'border': '1px solid #ddd'})

display(mode_dropdown, status_label, ui_container, output_area)

def clear_output_area():
    with output_area:
        clear_output(wait=True)

# ---------------------------------------------------------------
# Upload Mode
# ---------------------------------------------------------------
def setup_upload_mode():
    style_dropdown = widgets.Dropdown(
        options=["Pencil Sketch", "Watercolor", "Detail Enhance", "All Styles"],
        value="Pencil Sketch",
        description="Style:"
    )
    generate_btn = widgets.Button(description="Generate", button_style="success")
    save_btn = widgets.Button(description="Save All", button_style="info")

    ui_container.children = [style_dropdown, generate_btn, save_btn]
    status_label.value = "📂 Upload image(s) when ready."

    def on_generate_upload(_):
        clear_output_area()
        try:
            status_label.value = "📂 Select image(s) to upload..."
            uploaded = files.upload()
            if not uploaded:
                status_label.value = "⚠️ No files uploaded."
                return

            style = style_dropdown.value

            for i, (fname, content) in enumerate(uploaded.items(), 1):
                try:
                    img_pil = Image.open(io.BytesIO(content)).convert("RGB")
                    img_bgr = np.array(img_pil)[:, :, ::-1]
                except UnidentifiedImageError:
                    status_label.value = f"⚠️ Invalid image: {fname}"
                    continue

                with output_area:
                    clear_output(wait=True)
                    print(f"Processing image {i}/{len(uploaded)}: {fname}")

                    status_label.value = f"🎨 Applying {style} ({i}/{len(uploaded)})..."
                    if style == "All Styles":
                        show_all_styles(img_bgr)
                        for name, func in STYLE_FUNCS.items():
                            out = func(img_bgr)
                            save_image_bgr(out, f"{fname.split('.')[0]}__{name}.png")
                    else:
                        out = STYLE_FUNCS[style](img_bgr)
                        show_single_style(img_bgr, out, style)
                        save_image_bgr(out, f"{fname.split('.')[0]}__{style}.png")

                    # 🧹 Clean up memory each iteration
                    plt.close('all')
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            status_label.value = "✅ All images processed."
            after_generation_refresh()

        except Exception as e:
            status_label.value = f"❌ Upload error: {e}"

    def on_save_all(_):
        try:
            zip_name = "sketch_outputs.zip"
            with zipfile.ZipFile(zip_name, "w") as z:
                for root, _, files_list in os.walk(output_dir):
                    for f in files_list:
                        z.write(os.path.join(root, f), arcname=f)
            files.download(zip_name)
            status_label.value = "💾 Save completed!"
        except Exception as e:
            status_label.value = f"❌ Save failed: {e}"

    generate_btn.on_click(on_generate_upload)
    save_btn.on_click(on_save_all)

# ---------------------------------------------------------------
# Text Mode
# ---------------------------------------------------------------
def setup_text_mode():
    prompt_box = widgets.Textarea(
        placeholder="Describe your scene (e.g. 'A peaceful mountain village at sunrise, watercolor')",
        description="Prompt:",
        layout=widgets.Layout(width='100%', height='80px')
    )
    style_dropdown = widgets.Dropdown(
        options=["Pencil Sketch", "Watercolor", "Detail Enhance", "All Styles"],
        value="Watercolor",
        description="Style:"
    )
    generate_btn = widgets.Button(description="Generate", button_style="success")
    save_btn = widgets.Button(description="Save All", button_style="info")

    ui_container.children = [prompt_box, style_dropdown, generate_btn, save_btn]
    status_label.value = "🧠 Enter your text prompt."

    def on_generate_text(_):
        clear_output_area()
        prompt = prompt_box.value.strip()
        if not prompt:
            status_label.value = "⚠️ Prompt cannot be empty."
            return
        generated = generate_image_from_prompt(prompt, status_label)
        if generated is None:
            return

        style = style_dropdown.value
        with output_area:
            clear_output(wait=True)
            status_label.value = "🎨 Applying styles..."
            if style == "All Styles":
                show_all_styles(generated)
                for name, func in STYLE_FUNCS.items():
                    out = func(generated)
                    save_image_bgr(out, f"{sanitize_filename(prompt)[:40]}__{name}.png")
            else:
                out = STYLE_FUNCS[style](generated)
                show_single_style(generated, out, style)
                save_image_bgr(out, f"{sanitize_filename(prompt)[:40]}__{style}.png")
            status_label.value = "✅ Processing complete."
            after_generation_refresh()

    def on_save_all(_):
        try:
            zip_name = "sketch_outputs.zip"
            with zipfile.ZipFile(zip_name, "w") as z:
                for root, _, files_list in os.walk(output_dir):
                    for f in files_list:
                        z.write(os.path.join(root, f), arcname=f)
            files.download(zip_name)
            status_label.value = "💾 Save completed!"
        except Exception as e:
            status_label.value = f"❌ Save failed: {e}"

    generate_btn.on_click(on_generate_text)
    save_btn.on_click(on_save_all)

# ---------------------------------------------------------------
# Output Dropdown (for viewing generated files)
# ---------------------------------------------------------------
output_selector = widgets.Dropdown(
    options=["None"],
    value="None",
    description="Output:"
)

def refresh_output_dropdown():
    files_list = sorted([
        f for f in os.listdir(output_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    if files_list:
        output_selector.options = [str(i + 1) for i in range(len(files_list))]
        output_selector.value = "1"
    else:
        output_selector.options = ["None"]
        output_selector.value = "None"

def on_output_select(change):
    clear_output_area()
    selected_index = change["new"]
    if selected_index == "None":
        return
    files_list = sorted([
        f for f in os.listdir(output_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    idx = int(selected_index) - 1
    if 0 <= idx < len(files_list):
        img_path = os.path.join(output_dir, files_list[idx])
        img = cv2.imread(img_path)
        if img is not None:
            with output_area:
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                plt.title(files_list[idx])
                plt.axis("off")
                plt.show()

output_selector.observe(on_output_select, names="value")

# Add dropdown to UI after image generation completes
def after_generation_refresh():
    refresh_output_dropdown()
    if output_selector not in ui_container.children:
        ui_container.children += (output_selector,)

# ---------------------------------------------------------------
# Mode Switch Logic
# ---------------------------------------------------------------
def on_mode_change(change):
    if change["new"] == "Upload Image":
        setup_upload_mode()
    elif change["new"] == "Text Prompt":
        setup_text_mode()
    else:
        ui_container.children = []
        status_label.value = "Select mode to begin."

mode_dropdown.observe(on_mode_change, names="value")