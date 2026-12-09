import time
import torch
import streamlit as st
from diffusers import DiffusionPipeline

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(page_title="SDXL Image Generator", layout="wide")
st.title("SDXL Image Generator")
st.caption(
    "Baseline only – no NLP, object detection, verification, or feedback loop. "
    "Model: stabilityai/stable-diffusion-xl-base-1.0"
)

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"


# ---------------------------------------------------------------------------
# Load the model once and cache it across Streamlit reruns
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_pipeline():
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )

    # 8 GB VRAM optimisations
    pipe.enable_model_cpu_offload()   # أسرع من sequential على 8GB
    pipe.vae.enable_slicing()          # الطريقة الصحيحة بدل pipe.enable_vae_slicing()
    pipe.enable_attention_slicing("max")

    if hasattr(pipe, "_progress_bar_config"):
        pipe._progress_bar_config = {"disable": True}

    return pipe


# ---------------------------------------------------------------------------
# Sidebar – generation settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Generation settings")

    negative_prompt = st.text_area(
        "Negative prompt (optional)",
        value="blurry, low quality, distorted, watermark",
        height=80,
    )

    num_steps = st.slider(
        "Number of inference steps",
        min_value=10,
        max_value=50,
        value=30,
        step=1,
    )

    guidance_scale = st.slider(
        "Guidance scale",
        min_value=1.0,
        max_value=15.0,
        value=7.5,
        step=0.5,
    )

    seed = st.number_input(
        "Seed",
        min_value=0,
        max_value=2**32 - 1,
        value=42,
        step=1,
    )

    width = st.select_slider(
        "Width",
        options=[512, 640, 768, 896, 1024],
        value=1024,
    )

    height = st.select_slider(
        "Height",
        options=[512, 640, 768, 896, 1024],
        value=1024,
    )

    # Warn if the user selects a resolution that is likely to OOM on 8 GB.
    if width * height > 1024 * 1024:
        st.warning(
            "Resolutions above 1024×1024 may cause CUDA Out Of Memory on 8 GB VRAM. "
            "Reduce the resolution if generation fails."
        )


# ---------------------------------------------------------------------------
# Main area – prompt input and generation
# ---------------------------------------------------------------------------
prompt = st.text_area(
    "Prompt",
    value=(
        "A cinematic photograph of a futuristic city at sunset, "
        "highly detailed architecture, realistic lighting, "
        "atmospheric perspective, 4K photography."
    ),
    height=120,
)

generate_button = st.button("Generate Image", type="primary", use_container_width=True)

if generate_button:
    if not prompt.strip():
        st.error("Please enter a prompt before generating.")
    else:
        # Check CUDA before attempting to generate.
        if not torch.cuda.is_available():
            st.error(
                "CUDA is not available. "
                "Please install the CUDA 12.8 PyTorch build and update the NVIDIA driver."
            )
            st.stop()

        try:
            pipe = load_pipeline()
        except Exception as exc:
            st.error(f"Failed to load the model: {exc}")
            st.stop()

        # Create a reproducible generator.
        generator = torch.Generator(device="cuda").manual_seed(int(seed))

        with st.spinner("Generating image...", show_time=True):
            try:
                start = time.time()
                result = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt if negative_prompt.strip() else None,
                    num_inference_steps=int(num_steps),
                    guidance_scale=float(guidance_scale),
                    width=int(width),
                    height=int(height),
                    generator=generator,
                )
                elapsed = time.time() - start
            except torch.cuda.OutOfMemoryError:
                st.error(
                    "CUDA Out Of Memory. "
                    "Reduce the resolution or the number of inference steps and try again."
                )
                st.stop()
            except Exception as exc:
                st.error(f"Generation failed: {exc}")
                st.stop()

        image = result.images[0]

        st.success(f"Image generated in {elapsed:.2f} seconds.")
        st.image(image, caption=f"Seed: {seed} | Steps: {num_steps} | Guidance: {guidance_scale}", use_container_width=True)

        # Optional: let the user download the image.
        import io
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        st.download_button(
            label="Download image",
            data=buf.getvalue(),
            file_name=f"sdxl_{seed}.png",
            mime="image/png",
        )