"""
Tiny client that calls the deployed Modal endpoint and saves the result.

Usage:
    python client_example.py "a pixel-art cat riding a skateboard"

If you don't pass a prompt, a default demo prompt is used.
You can override the endpoint URL with the FLUX_LORA_URL env var, e.g.
    FLUX_LORA_URL=https://you--todd-toy-flux-lora-fluxlora-generate.modal.run \
        python client_example.py "..."
"""

import base64
import os
import sys
import time

import requests  # pip install requests

# Replace this with the URL printed by `modal deploy` (or set FLUX_LORA_URL).
DEFAULT_URL = "https://YOUR-WORKSPACE--todd-toy-flux-lora-fluxlora-generate.modal.run"


def main() -> None:
    url = os.environ.get("FLUX_LORA_URL", DEFAULT_URL)
    if "YOUR-WORKSPACE" in url:
        print(
            "Set FLUX_LORA_URL env var or edit DEFAULT_URL in this file "
            "to point at your deployed endpoint.",
            file=sys.stderr,
        )
        sys.exit(1)

    prompt = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "a serene mountain landscape at sunrise, painterly style"
    )

    payload = {
        "prompt": prompt,
        "width": 1024,
        "height": 1024,
        "num_inference_steps": 28,
        "guidance_scale": 3.5,
        "lora_scale": 1.0,
        # "seed": 42,  # uncomment to reproduce a specific image
    }

    print(f"POST {url}")
    print(f"  prompt: {prompt!r}")
    t0 = time.time()
    resp = requests.post(url, json=payload, timeout=10 * 60)
    resp.raise_for_status()
    data = resp.json()
    print(f"Got response in {time.time() - t0:.1f}s, seed={data['seed']}")

    out = "out.png"
    with open(out, "wb") as f:
        f.write(base64.b64decode(data["image_b64"]))
    print(f"Wrote {out} ({data['width']}x{data['height']})")


if __name__ == "__main__":
    main()
