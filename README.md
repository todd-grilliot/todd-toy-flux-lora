# Toy FLUX.1 LoRA on Modal

A single-file [Modal](https://modal.com) app that serves a custom-trained
FLUX.1-dev LoRA (`yankeehotelfoxtrot51/todd-toy-lora`) behind an HTTP endpoint.
Built as a tiny demo for a talk -- one POST endpoint, returns a base64 PNG.

## What it does

- Loads `black-forest-labs/FLUX.1-dev` in bf16 on an L40S (48GB VRAM).
- Loads the LoRA `todd_toy_lora_v1_000001500.safetensors` on top.
- Exposes `POST /generate` and `GET /health` via FastAPI.
- Pre-bakes the ~24GB of model weights into the Modal image's volume during
  build, so cold starts only pay the GPU container start + load time
  (~30-60s), not download time.

## Prerequisites

1. **Modal account + CLI**

   ```bash
   pip install modal
   modal setup
   ```

2. **HuggingFace token with FLUX.1-dev access**

   FLUX.1-dev is gated. Visit
   <https://huggingface.co/black-forest-labs/FLUX.1-dev> while logged in,
   accept the license, then create a read token at
   <https://huggingface.co/settings/tokens>.

3. **Modal secret named `hf-secret`**

   The app expects a Modal secret called `hf-secret` containing `HF_TOKEN`.
   If you already have this from another project (e.g. `pixel_engine`),
   you're good. Otherwise:

   ```bash
   modal secret create hf-secret HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
   ```

## Deploy

```bash
modal deploy flux_lora_app.py
```

The first deploy will take a while (it downloads FLUX + LoRA into a Modal
Volume during the image build). Subsequent deploys reuse the cached weights
and are fast.

After deploy you'll see URLs like:

```
https://<workspace>--todd-toy-flux-lora-fluxlora-generate.modal.run
https://<workspace>--todd-toy-flux-lora-fluxlora-health.modal.run
```

## Local dev

```bash
modal serve flux_lora_app.py
```

Hot-reloads on file save and gives you a temporary URL for testing.

## Calling the endpoint

### curl

```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a serene mountain landscape at sunrise"}' \
  https://<workspace>--todd-toy-flux-lora-fluxlora-generate.modal.run \
  | python -c "import sys,json,base64; open('out.png','wb').write(base64.b64decode(json.load(sys.stdin)['image_b64']))"
```

### Python

See `client_example.py`. Set the URL via env var:

```bash
export FLUX_LORA_URL="https://<workspace>--todd-toy-flux-lora-fluxlora-generate.modal.run"
python client_example.py "a pixel-art cat riding a skateboard"
```

### From a JS / browser demo app

```js
const res = await fetch(URL, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ prompt, width: 1024, height: 1024 }),
});
const { image_b64 } = await res.json();
imgEl.src = `data:image/png;base64,${image_b64}`;
```

## Request schema

```jsonc
{
  "prompt":              "required string",
  "width":               1024,   // optional, rounded down to multiple of 16, clamped 256..1536
  "height":              1024,   // optional, same rules
  "num_inference_steps": 28,     // optional, clamped 1..50
  "guidance_scale":      3.5,    // optional, Flux default
  "lora_scale":          1.0,    // optional, 0.0 disables LoRA, >1.0 amps it up
  "seed":                null    // optional int; null => random, response echoes the seed used
}
```

Response:

```jsonc
{
  "image_b64": "<base64-encoded PNG>",
  "format":    "png",
  "width":     1024,
  "height":    1024,
  "seed":      1234567890
}
```

## Auto-generated docs

`@modal.fastapi_endpoint(docs=True)` exposes a Swagger UI at
`https://<workspace>--todd-toy-flux-lora-fluxlora-generate.modal.run/docs`.

## Notes for the live demo

- The endpoint is **open** (no auth). For a one-day demo this is fine; just
  don't post the URL on Twitter.
- Containers scale to zero when idle. To avoid a cold start during your talk,
  hit `/health` (or fire one warm-up `/generate`) a couple minutes before you
  go on stage. The 5-minute `scaledown_window` keeps it warm between calls.
- Default ~28 steps at 1024x1024 on L40S takes ~10-15 seconds per image.
  Drop to 1024x768 + 20 steps if you want it snappier.
- To switch GPUs (e.g. to A100), edit `gpu="L40S"` in `flux_lora_app.py`.

## Browser demo app

A zero-dependency single-page app lives in `demo/index.html`. It has a prompt
box, advanced sliders (steps / guidance / lora_scale / seed), and renders the
returned image inline. The Modal endpoint URL is hardcoded at the top of the
`<script>` block -- if you redeploy under a different workspace or app name,
update `GENERATE_URL` and `HEALTH_URL`.

The page also fires a `/health` ping on load to start warming a Modal
container in the background, so the first real Generate click is faster.

### Run locally

```bash
# from the repo root
python -m http.server 8000 --directory demo
```

Then open <http://localhost:8000>. You can also just double-click
`demo/index.html` to open it as a local file -- the browser's `fetch()` will
hit the Modal endpoint directly.

### Deploy to Vercel (for the talk)

The `demo/` folder is a self-contained static site. From that folder:

```bash
cd demo
npx vercel            # first time: links / creates a project, then deploys preview
npx vercel --prod     # promote to a production URL
```

Or via the Vercel dashboard: import this repo and set the **Root Directory**
to `demo`. No build command, no framework -- it's just an `index.html`.

After the talk, take it down with `npx vercel remove <project-name>` (or
delete the project from the dashboard) so the open Modal endpoint isn't
publicly linked anymore.

## Files

- `flux_lora_app.py` -- the Modal app (single file, all the logic).
- `client_example.py` -- minimal Python client that saves the image to disk.
- `demo/index.html` -- standalone single-page browser demo (Vercel-ready).
- `demo/vercel.json` -- Vercel config (clean URLs).
- `requirements.txt` -- local dev deps (just `modal`).
