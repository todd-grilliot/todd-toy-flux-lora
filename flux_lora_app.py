"""
Modal HTTP endpoint serving FLUX.1-dev + a custom LoRA for text-to-image.

Deploy:
    modal deploy flux_lora_app.py

Local dev (hot-reloads on save, gives you a temporary URL):
    modal serve flux_lora_app.py

Once deployed, the POST endpoint URL is printed by `modal deploy`.
It looks like: https://<workspace>--todd-toy-flux-lora-fluxlora-generate.modal.run
"""

import base64
import io
import os

import modal

# ---------- Configuration ----------

APP_NAME = "todd-toy-flux-lora"

# Where HuggingFace caches downloaded models inside the container. We point
# both `HF_HOME` and `cache_dir` here so a single Modal Volume holds everything
# and survives across cold starts / deploys.
HF_CACHE_DIR = "/cache/hf"

# Base model (gated on HuggingFace -- requires an HF token in `hf-secret`
# with read access to black-forest-labs/FLUX.1-dev).
FLUX_BASE_MODEL = "black-forest-labs/FLUX.1-dev"

# Your trained LoRA on the Hub.
LORA_REPO_ID = "yankeehotelfoxtrot51/todd-toy-lora"
LORA_FILENAME = "todd_toy_lora_v1_000001500.safetensors"

# Modal secret containing HF_TOKEN. Reuses the same secret name as pixel_engine
# so you don't need to create a new one.
HF_SECRET_NAME = "hf-secret"

# Persistent volume for HF model cache. First deploy will populate it during
# image build; subsequent deploys / cold starts reuse the cached weights.
hf_cache_vol = modal.Volume.from_name(
    "flux-lora-hf-cache", create_if_missing=True
)


# ---------- Image build ----------


def _prefetch_models() -> None:
    """Run at image build time to download FLUX + LoRA into the cache volume.

    Doing this during build (rather than at container start) means cold-start
    containers don't have to re-download ~24GB of weights every time -- they
    just `mmap` from the volume.
    """
    from huggingface_hub import hf_hub_download, login, snapshot_download

    login(token=os.environ["HF_TOKEN"])

    # Full snapshot of FLUX.1-dev (transformer, VAE, text encoders, tokenizer).
    snapshot_download(
        repo_id=FLUX_BASE_MODEL,
        cache_dir=HF_CACHE_DIR,
        # Skip .onnx / fp32 variants we never use.
        ignore_patterns=["*.onnx", "*.onnx_data", "*.fp32.*", "*.msgpack"],
    )

    # Just the single LoRA file we trained.
    hf_hub_download(
        repo_id=LORA_REPO_ID,
        filename=LORA_FILENAME,
        cache_dir=HF_CACHE_DIR,
    )


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        # Pinned versions known to work together with Flux + LoRA loading.
        "torch==2.5.1",
        "diffusers==0.31.0",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "peft==0.13.2",
        "sentencepiece==0.2.0",
        "protobuf==5.28.3",
        "pillow==11.0.0",
        "huggingface_hub[hf_transfer]==0.26.2",
        "fastapi[standard]==0.115.4",
    )
    .env(
        {
            # Faster downloads from the Hub (uses Rust-based hf_transfer).
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
        }
    )
    .run_function(
        _prefetch_models,
        secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
        volumes={"/cache": hf_cache_vol},
    )
)


app = modal.App(name=APP_NAME, image=image)


# ---------- Serving class ----------


@app.cls(
    gpu="L40S",  # 48GB VRAM is plenty for Flux.1-dev in bf16; cheaper than A100.
    volumes={"/cache": hf_cache_vol},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    # Keep an idle container alive for 5 min between requests so back-to-back
    # demo calls don't pay cold-start cost.
    scaledown_window=300,
    timeout=10 * 60,
    # Min container = 0 by default (scale to zero when idle, save $$). For a
    # live talk you can `modal deploy` then hit the endpoint once a few minutes
    # before going on stage to warm a container.
)
class FluxLora:
    @modal.enter()
    def load_pipeline(self) -> None:
        """Load Flux + LoRA into GPU memory once per container."""
        import torch
        from diffusers import FluxPipeline
        from huggingface_hub import login

        login(token=os.environ["HF_TOKEN"])

        print(f"[load] loading {FLUX_BASE_MODEL} in bf16...")
        self.pipe = FluxPipeline.from_pretrained(
            FLUX_BASE_MODEL,
            torch_dtype=torch.bfloat16,
            cache_dir=HF_CACHE_DIR,
        ).to("cuda")

        print(f"[load] loading LoRA {LORA_REPO_ID}/{LORA_FILENAME}...")
        self.pipe.load_lora_weights(
            LORA_REPO_ID,
            weight_name=LORA_FILENAME,
            cache_dir=HF_CACHE_DIR,
            adapter_name="toy",
        )
        # Activate the adapter at full strength by default; per-request
        # overrides can pass `lora_scale` to tune it.
        self.pipe.set_adapters(["toy"], adapter_weights=[1.0])

        print("[load] ready.")

    @modal.fastapi_endpoint(method="POST", docs=True)
    def generate(self, body: dict):
        """POST /generate -- text-to-image with the LoRA applied.

        Request body (JSON):
            {
                "prompt":               str,   required
                "width":                int,   default 1024 (rounded to /16)
                "height":               int,   default 1024 (rounded to /16)
                "num_inference_steps":  int,   default 28   (clamped 1..50)
                "guidance_scale":       float, default 3.5
                "lora_scale":           float, default 1.0  (0.0 disables LoRA)
                "seed":                 int|null, default null (random)
            }

        Response (JSON):
            {
                "image_b64": "<base64 PNG>",
                "format":    "png",
                "width":     int,
                "height":    int,
                "seed":      int       # echoed back so you can reproduce
            }
        """
        import random
        import time

        import torch
        from fastapi import HTTPException

        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise HTTPException(status_code=400, detail="`prompt` is required")

        # Flux requires width/height divisible by 16. Round + clamp to a
        # demo-friendly range so an open endpoint can't be asked for 4096x4096.
        def _round_dim(v, default):
            try:
                v = int(v)
            except (TypeError, ValueError):
                v = default
            v = max(256, min(1536, v))
            return (v // 16) * 16

        width = _round_dim(body.get("width", 1024), 1024)
        height = _round_dim(body.get("height", 1024), 1024)

        steps = int(body.get("num_inference_steps", 28))
        steps = max(1, min(50, steps))

        guidance_scale = float(body.get("guidance_scale", 3.5))
        lora_scale = float(body.get("lora_scale", 1.0))

        seed = body.get("seed")
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        seed = int(seed)
        generator = torch.Generator("cuda").manual_seed(seed)

        print(
            f"[gen] prompt={prompt!r} {width}x{height} steps={steps} "
            f"guidance={guidance_scale} lora_scale={lora_scale} seed={seed}"
        )
        t0 = time.time()
        image = self.pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            # diffusers passes this through to the LoRA layers.
            joint_attention_kwargs={"scale": lora_scale},
        ).images[0]
        print(f"[gen] done in {time.time() - t0:.1f}s")

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "image_b64": b64,
            "format": "png",
            "width": width,
            "height": height,
            "seed": seed,
        }

    @modal.fastapi_endpoint(method="GET")
    def health(self):
        """GET /health -- cheap check that a container is up and warm."""
        return {"ok": True, "model": FLUX_BASE_MODEL, "lora": LORA_FILENAME}
