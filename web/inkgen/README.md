---
title: inkgen
emoji: 🖋️
colorFrom: gray
colorTo: pink
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Tattoo art with Inkgen, FLUX.2 klein, fal, Gemini or OpenAI.
---

# inkgen

Inkgen draws tattoo artwork from a few words: type a subject, get black
tattoo-flash linework on white, a source image for a DrawingBot V3
acquisition. Model:
[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
(Apache-2.0), 8 steps, no guidance, on ZeroGPU. The page keeps the last image
while another draws. **New variation** submits the current subject again.
For Inkgen, klein and fal, the app chooses a random seed by default and for every
variation. To repeat an Inkgen image on the same runtime, turn off **Random
seed** and enter the seed shown under the image. Keep the subject and settings
the same. Zero is valid.

## Choose a provider

**Inkgen** requires no paid-provider key. The page also offers **fal**,
**Google Gemini** and **OpenAI**, with a reviewed model picker. A server that
has stable-diffusion.cpp and FLUX.2 [klein] 4B (Apache-2.0) on its own disk
also offers **klein**, which needs no key either: see *Local configuration*.
The page generates one source image from a subject. The HTTP API also edits
a picture (`POST /api/edit`): `gemini-nano-banana-3`, or klein when that
provider is set up, with the picture sent as base64 rather than a file
upload. `POST /api/decompose` and `POST /api/preview-skin` use the same
Gemini model. Arbitrary model endpoints are not part of this API.
Inkmap places source images as they are; the art pipeline makes their strokes with DrawingBot V3.

For a cloud provider, paste the key itself into **Your provider API key**.
The password field masks it on screen. The generator backend receives it and
uses it only for that request's selected provider; using a hosted generator
therefore means trusting its operator with the key. It is never written to a
file, metadata, downloads, browser storage, or shared environment variables.
Gradio run history and monitoring are disabled. The field clears on provider
change, **Clear key**, refresh, and every 15 minutes. An already submitted
request keeps its credential until it finishes; clearing the field does not
cancel or refund a paid request. The API does not automatically retry paid jobs.

On a Hugging Face Space, visitors supply their own cloud key for each request,
even when the operator has configured a provider key in Space Secrets. A
missing or rejected key ends the request. New variations on a cloud provider
are additional paid requests.

Supported models:

| Provider | Models |
| --- | --- |
| klein (this machine) | `flux-2-klein-4b` |
| fal | `fal-ai/flux/schnell`, `fal-ai/flux-2-pro` |
| Google Gemini | `gemini-3.1-flash-image`, `gemini-3-pro-image`, `gemini-nano-banana-3` |
| OpenAI | `gpt-image-2.5-flare`, `gpt-image-2.5-sunburst` |

fal requests one 1024 × 1024 PNG with a seed. Inkgen polls the fal queue
after submission. If polling times out, check the request in fal's history
before submitting again. The job can still finish and incur a charge.

OpenAI requests one 1024 × 1024 PNG at medium quality.
Gemini requests a 1K image through Interactions, with server-side interaction
storage disabled. The default frame is a square JPEG. A listed aspect ratio
(`1:1`, `3:4`, `4:3`, `9:16`, `16:9`) changes that frame; fal and OpenAI refuse
any ratio other than `1:1`. A transparent background is only
`gemini-nano-banana-3`, and that request asks for a PNG. The original bytes
are retained alongside the PNG preview. Availability, billing and content
rules belong to the selected provider and account. Seed and immutable model
revision are reported as unavailable when the service does not provide them.
The returned image's actual dimensions are recorded.

## Local configuration

The public repository includes `.env.example`. Copy it to the git-ignored
`.env` beside it, preserving any existing credentials. Fill only the optional
`FAL_KEY`, `GEMINI_API_KEY` or `OPENAI_API_KEY` you use. The backend reads these
literal assignments, including optional `export`; it does not execute shell
commands or expand variables. A `.env` beside `app.py` is also supported.
Process environment variables take precedence over both files.

Off the Hub, `INKGEN_PROVIDER` on the serving node sets the page's initial
selection and the provider used when an API request omits `provider`. It
defaults to `inkgen`. With `klein`, `fal`, `gemini` or `openai` as the default, the
launcher uses `requirements.txt.api` and the service skips loading local model
weights at startup. To serve the local Inkgen model, install
`requirements.txt.local`.

`INKGEN_KLEIN_CLI` (stable-diffusion.cpp's `sd-cli`) and `INKGEN_KLEIN_MODELS`
(a directory with `flux-2-klein-4b-Q4_0.gguf`, `Qwen3-4B-Q4_K_M.gguf` and
`flux2-vae.safetensors`) set up provider `klein`; without both it is not
offered. Each klein request runs `sd-cli` once: it loads the 4-bit weights,
draws four steps at about a megapixel with the seed you give (or a random one)
and exits, so the model holds its 5 GB or so of memory only while it draws.
A klein request takes `subject`, `style`, `seed` and any of the aspect ratios
Gemini takes. Its prompt also asks for one large design filling most of the
frame: without it klein drew its subjects small, so a design came out smaller
than its stated size. It answers in the cloud providers' `tatbot.inkgen-result/2`,
with the seed and the three weight files it used. The file it writes has to
be a complete PNG; a header that only says IHDR is an error, and so is a
chunk-valid file whose image data does not inflate. Its log is
accepted even when the bytes are not UTF-8, so one stray byte cannot drop a
finished picture or hide a failure. `POST /api/edit` with
`provider: klein`, `image_base64` and `instruction` (and optionally `seed` and
`aspect_ratio`) redraws a picture with one change, the picture itself as klein's
reference, on a white background.

On a Space, the backend reads its process environment, skips both `.env`
files and always uses Inkgen as the default provider. Keep keys out of
static frontend build variables, which are exposed to browser JavaScript.

    POST /api/generate   {"provider": "inkgen", "subject": "a swallow carrying a rose", "seed": 42}
                         → {png_base64, seed, prompt, model, model_revision, settings,
                            request_sha256, png_sha256, seconds}
    GET  /api/health

For a cloud request, set `provider` to `fal`, `gemini` or `openai` and
optionally choose a model from the table above.
Send a request-specific key in the **`X-Provider-Key` HTTP header**, never in
the URL or request JSON. Off the
Hub, leaving the header or the page's key field empty uses the selected
provider's configured key, so the request can bill the operator's account.
Inkgen trims surrounding whitespace and checks that the key fits
in a Latin-1 HTTP header, contains no spaces or controls and is at most 512
characters long. Invalid keys return 400 before admission. For fal,
`parameters.seed` records the seed sent and the result's `seed` is the integer
fal returned, or `null` if unavailable. Omit `seed` for Gemini and OpenAI.
`style` remains an optional replacement for the default look. Diffusion settings
such as `steps` and `guidance` belong to the local Inkgen request contract.

Local Inkgen batches and the serving API use the same PNG encoder and report
the SHA-256 of the returned PNG bytes in `tatbot.inkgen-result/1`.
From this directory, `python batch.py status <job-dir>` shows the
last saved counts even while a worker holds the job lock. Both `batch.py plan`
and `batch.py run` check each requested subject (up to 120 characters) and the
optional style (up to 160) after collapsing whitespace, before freezing the job.
A planner or worker holds that lock while it freezes the first request in a
directory. A competing creator gets a busy error during the write.
`batch.py plan` prints the job ID from the frozen manifest, including when
reopening an older job with a blank style. Subsequent runs must match the
frozen request, including its backend, model revision and subject order.
When reading an existing job, the worker verifies that the contents of
`.job/request.json` still hash to the recorded job ID.
`plan` freezes a local job. To plan and then run it locally on the same
weights, export `INKGEN_MODEL_REVISION` with the model's 40-character commit ID
for both commands. For an HTTP batch, start with `run --api URL` in a fresh
job directory. Supply an absolute base URL such as `http://localhost:7860`.
The worker checks the scheme, host and port before creating the job.
Set `INKGEN_MODEL_REVISION` on the batch client to pin the
endpoint requests. If omitted, the job manifest keeps a null revision even
when the endpoint reports the revision it used.

The worker refuses a completed artwork library that lacks a frozen request
before creating its `.job` directory. A failed resume releases the lock
so a repaired job can retry. When a conversion needs a cached raster, the
worker checks the PNG bytes and the metadata sidecar's `png_sha256` against
the ledger. If a run stops after saving an item's first PNG and sidecar but
before recording the PNG digest in the ledger, resume verifies the sidecar's
item key, frozen request and PNG digest and continues with conversion. A
missing or mismatched pair costs one new generation on that attempt.
An accepted image with intact published artifacts and PNG needs no private
sidecar until it is reconverted.

If a batch file write raises an error, the worker removes its temporary copy
before retrying. A failed publication can reuse the retained raster. When
reconversion drops published artifacts for a new conversion key, the ledger
updates before old files are removed so an interrupted ledger write keeps both
the published artifacts and the retained rasters.

`batch.py run --max-attempts N` gives each candidate up to N attempts each
time the command runs. The ledger counts attempts across runs.
If a worker stops just after recording a refusal, a duplicate, or a final
failed attempt, rerun the same batch command. Resume uses the remaining
replacement budget, if any, to try a fresh seed for the unfilled slot.

Cloud replies use `tatbot.inkgen-result/2`: `provider`, `parameters`,
nullable `seed` and `model_revision`, numeric `usage` counters when available,
actual image dimensions, request digest and byte hashes. Credentials never enter
the request digest. `source_base64` retains the exact provider output, identified
by `source_media_type` and `source_sha256`. For a PNG source, `png_base64`
reuses the validated source bytes. JPEG and WebP sources get a PNG preview.
The page offers both PNG and original-source downloads plus the metadata file.
Cloud results are not accepted as reproducible local batch evidence.

Provider interfaces: [fal](https://fal.ai/models/fal-ai/flux/schnell/api),
[Gemini](https://aistudio.google.com/docs/image-generation),
[OpenAI](https://developers.openai.com/api/docs/guides/image-generation).

The page and API share the same quotas. On the Space, each admitted request
counts toward its address's minute and daily limits. Requests that use the
Inkgen GPU also count toward the service's daily GPU-seconds budget. The API
returns 429 when the address has reached a limit and 503 when the request
would exceed the GPU budget. Both refusals include `retry_after_s`, rounded up to whole
seconds. A daily charge expires exactly 24 hours after admission.
With address limits enabled, the next admission check clears addresses whose
last charge expired. With both address limits disabled, the process keeps
no per-address history.
Off the Hub these limits are off
unless `INKGEN_PER_IP_PER_MIN`, `INKGEN_PER_IP_PER_DAY` or
`INKGEN_DAILY_BUDGET_S` sets them. One image draws at a time. During a render,
`/api/health` reports `inference_in_flight` as 1 and `inference_running_s` as elapsed
seconds. When idle, it reports 0 and `null`. A caller past the queue limit gets *busy*
at once. A local Inkgen request naming a different model or revision returns 400.

Each health probe reads the idle countdown, last completion time and number
of active requests together. A probe leaves the countdown untouched.

When `TURNSTILE_SECRET` is set, `POST /api/generate`, `POST /api/edit`,
`POST /api/decompose` and `POST /api/preview-skin` each require a nonblank
`turnstile` string. A missing or malformed token returns 400. A negative
verification returns 403. A verifier outage or unreadable verdict returns
503. Each response includes the JSON error and the API's CORS headers.

Run the model-free suite, including the HTTP and Gradio adapters, from the
repository root with the API dependencies:

```sh
uvx --with pytest --with-requirements web/inkgen/requirements.txt.api pytest -q web/inkgen/tests/
```

On a configured fleet, `tatbot inkgen ctl -- status` checks the background
process on the node with the `inkgen` role. The same command accepts
`start`, `stop` or `logs` in place of `status`. Use
`tatbot inkgen status` to probe that service or `tatbot inkgen status --space`
to probe the hosted generator. The private engineering checkout also provides
`tatbot inkgen deploy` to publish the Space payload. See `docs/inkmap.md`.

The Space and the local model worker share a PyTorch pin. Choose it from
Hugging Face’s [supported ZeroGPU versions](https://huggingface.co/docs/hub/spaces-zerogpu#supported-versions).
After a pin change, refresh an existing model worker from the checkout on the
inkgen node before its next start. The launcher reuses any environment whose
imports succeed.

```sh
uv pip install -p "${INKGEN_HOME:-$HOME/.cache/tatbot/inkgen}/venv/bin/python" -r web/inkgen/requirements.txt.local
```
