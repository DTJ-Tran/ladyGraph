"""Modal App: SGLang host for google/gemma-4-E4B-it with GPU-snapshot cold start.

Model:    google/gemma-4-E4B-it (dense, about 4B effective parameters, gated on Hugging Face).
Runtime:  lmsysorg/sglang (a pinned release with Gemma 4 support).
Endpoints (OpenAI compatible): GET /health, GET /v1/models, POST /v1/chat/completions.

References
  SGLang Gemma 4 cookbook:  https://docs.sglang.io/cookbook/autoregressive/Google/Gemma4
  SGLang structured output: https://docs.sglang.io/docs/advanced_features/structured_outputs
  Modal GPU snapshots:      https://modal.com/docs/examples/sglang_snapshot

This file replaces the Clef recipe (deploy_clef_sglang.py). What changed:
  - Model and image: Cloudflare/clef-flash on lmsysorg/sglang:dev-clef becomes Gemma 4 E4B on a release tag.
  - Endpoint: Clef served POST /v1/systemone (one forward pass, no text). Gemma serves the normal
    OpenAI chat API, so warm-up and tests use /v1/chat/completions.
  - Flags: --trust-remote-code and the Clef-only limits are gone. --reasoning-parser gemma4 and
    --tool-call-parser gemma4 come from the cookbook. --served-model-name pins the name clients send.
  - GPU: the Clef model needed 40 GB for its mamba cache. E4B has no mamba cache, so memory is set
    with --mem-fraction-static as the cookbook does.
  - The snapshot lifecycle (startup, sleep, wake_up) is the same as in the Clef recipe and Modal's example.

Structured output
  SGLang enforces a JSON schema when a request carries
  response_format={"type": "json_schema", "json_schema": {"name": ..., "schema": ...}}.
  The default grammar backend is XGrammar, so no launch flag is needed.
  Gemma 4 does not think unless asked, which suits extraction.

Run without deploying (ephemeral app, stops when the command ends):
  modal run update/ladyGraph/modal_deploy/deploy_gemma.py
  modal run update/ladyGraph/modal_deploy/deploy_gemma.py --prompt "Say hi in Vietnamese."

Deploy (permanent; this keeps the same URL as the existing gemma-e4b-datagen endpoint):
  modal deploy update/ladyGraph/modal_deploy/deploy_gemma.py
  URL: printed by the deploy command; put it, without a trailing /v1, in the environment variable GEMMA_URL

Use from ladyGraph (LiteLLM over the OpenAI route; the base URL must end in /v1):
  LlmConfig(backend="litellm", model="google/gemma-4-E4B-it", api_base="<url>/v1")

Cold start
  First boot: startup() loads weights, warms up, sleeps, and Modal takes the snapshot.
  Restore:    wake_up() reloads the GPU from the CPU backup.
  Idle for 5 minutes: the container scales down and the next request restores from the snapshot.
"""

from __future__ import annotations

import json
import subprocess
import time

import modal

MINUTES = 60
SGLANG_PORT = 30000
MODEL_NAME = "google/gemma-4-E4B-it"
MODEL_REVISION = "main"          # pin to a commit sha for reproducible builds
N_GPU = 1
GPU = "A100-40GB"                # E4B weights are about 16 GB in bf16; the headroom is for the KV cache
SGLANG_IMAGE = "lmsysorg/sglang:v0.5.23"
CONTEXT_LENGTH = 32768           # tokens per request. The running endpoint reports 16384; long documents need more.
MEM_FRACTION_STATIC = 0.85       # cookbook value for E4B
MAX_RUNNING_REQUESTS = 32
HF_SECRET_NAME = "huggingface"   # Gemma is a gated repository, so the token comes from this secret

# /hf-cache is empty in the image, which avoids the "cannot mount on non-empty path" error
# (the SGLang image pre-populates /root/.cache/huggingface).
HF_CACHE = "/hf-cache"

sglang_image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])
    .env({
        "HF_HOME": HF_CACHE,
        "HF_XET_HIGH_PERFORMANCE": "1",
        # keep inductor single-threaded so the snapshot is deterministic
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    })
)

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

app = modal.App(name="gemma-e4b-sglang")


# ── lifecycle helpers ──────────────────────────────────────────────────────────

def _wait_ready(process: subprocess.Popen, timeout: int = 10 * MINUTES) -> None:
    """Poll GET /health until SGLang reports 200 or the process dies."""
    import requests
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if process.poll() is not None:
                raise RuntimeError(f"SGLang process exited with code {process.returncode}")
            requests.get(f"http://127.0.0.1:{SGLANG_PORT}/health", timeout=2).raise_for_status()
            return
        except RuntimeError:
            raise
        except Exception:
            time.sleep(1)
    raise TimeoutError(f"SGLang not ready within {timeout}s")


def _warmup() -> None:
    """Send three short chat requests so CUDA graphs are captured before the snapshot."""
    import requests
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Hello, how are you?"}],
        "max_tokens": 16,
    }
    for _ in range(3):
        requests.post(
            f"http://127.0.0.1:{SGLANG_PORT}/v1/chat/completions", json=payload, timeout=60,
        ).raise_for_status()


def _sleep() -> None:
    """POST /release_memory_occupation: SGLang moves GPU tensors to CPU.
    Must run before Modal takes the GPU snapshot.
    """
    import requests
    requests.post(
        f"http://127.0.0.1:{SGLANG_PORT}/release_memory_occupation", json={},
    ).raise_for_status()


def _wake_up() -> None:
    """POST /resume_memory_occupation: reload GPU tensors from the CPU backup.
    Runs on every restore from the snapshot.
    """
    import requests
    requests.post(
        f"http://127.0.0.1:{SGLANG_PORT}/resume_memory_occupation", json={},
    ).raise_for_status()


# ── app class ──────────────────────────────────────────────────────────────────

@app.cls(
    image=sglang_image,
    gpu=f"{GPU}:{N_GPU}" if N_GPU > 1 else GPU,
    scaledown_window=5 * MINUTES,
    timeout=10 * MINUTES,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    max_containers=3,
    volumes={HF_CACHE: hf_cache_vol},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
@modal.concurrent(target_inputs=8, max_inputs=64)
class GemmaE4B:

    @modal.enter(snap=True)
    def startup(self) -> None:
        """First cold start only: load the model, warm up, sleep, and the snapshot is captured.

        SGLang flags:
          --served-model-name         the name clients put in "model"
          --context-length            maximum tokens per request (prompt plus answer)
          --mem-fraction-static       share of GPU memory for weights and the KV cache
          --reasoning-parser gemma4   splits Gemma's thinking from the answer (off unless requested)
          --tool-call-parser gemma4   parses Gemma's tool-call format; unused by ladyGraph, harmless
          --enable-memory-saver       lets SGLang release and resume GPU memory on demand
          --enable-weights-cpu-backup copies weights to CPU RAM before sleep() so they survive the snapshot
        """
        cmd = [
            "sglang", "serve",
            "--model-path", MODEL_NAME,
            "--revision", MODEL_REVISION,
            "--served-model-name", MODEL_NAME,
            "--host", "0.0.0.0",
            "--port", str(SGLANG_PORT),
            "--tp", str(N_GPU),
            "--context-length", str(CONTEXT_LENGTH),
            "--mem-fraction-static", str(MEM_FRACTION_STATIC),
            "--max-running-requests", str(MAX_RUNNING_REQUESTS),
            "--reasoning-parser", "gemma4",
            "--tool-call-parser", "gemma4",
            "--enable-metrics",
            "--enable-memory-saver",
            "--enable-weights-cpu-backup",
        ]
        print("Starting SGLang (gemma-4-E4B-it):", *cmd, flush=True)
        self.process = subprocess.Popen(cmd)
        _wait_ready(self.process)
        print("SGLang ready, warming up CUDA graphs...", flush=True)
        _warmup()
        print("Warm-up done, releasing GPU for the snapshot.", flush=True)
        _sleep()

    @modal.enter(snap=False)
    def wake_up(self) -> None:
        """Every restore from the GPU snapshot: reload weights from CPU to GPU."""
        print("Restoring from GPU snapshot, resuming memory occupation...", flush=True)
        _wake_up()
        print("GPU memory resumed, ready to serve.", flush=True)

    @modal.web_server(port=SGLANG_PORT, startup_timeout=15 * MINUTES)
    def serve(self) -> None:
        """Expose the SGLang HTTP server. Every route is proxied as it is."""
        pass

    @modal.exit()
    def stop(self) -> None:
        """Terminate the SGLang subprocess when the container shuts down."""
        self.process.terminate()


# ── ephemeral smoke test: `modal run deploy_gemma.py` ──────────────────────────

SMOKE_SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "word": {"type": "string"},
                    "type": {"type": "string", "enum": ["Rule", "Body"]},
                    "quote": {"type": "string"},
                },
                "required": ["word", "type", "quote"],
            },
        },
    },
    "required": ["candidates"],
}

SMOKE_PASSAGE = ("Điều 5. Định mức chi phí tiếp khách tối đa là 70% ngân sách đã duyệt. "
                 "Điều 6. Chi phí hội nghị do Ban Tài chính phê duyệt.")


def _post(url: str, body: dict, timeout: int) -> dict:
    import requests
    response = requests.post(url, json=body, timeout=timeout)
    response.raise_for_status()
    return response.json()


@app.local_entrypoint()
def test(prompt: str = "Say hello in Vietnamese, in one sentence."):
    import requests

    url = GemmaE4B().serve.get_web_url()
    print(f"endpoint:  {url}")
    print(f"api_base:  {url}/v1")

    # 1. wait for the server, then read the served name and context window
    deadline = time.time() + 15 * MINUTES
    while True:
        try:
            requests.get(f"{url}/health", timeout=30).raise_for_status()
            break
        except Exception:
            if time.time() > deadline:
                raise
            time.sleep(5)
    models = requests.get(f"{url}/v1/models", timeout=30).json()["data"][0]
    print(f"model:     {models['id']}  max_model_len={models.get('max_model_len')}")

    # 2. plain chat
    reply = _post(f"{url}/v1/chat/completions", {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
        "temperature": 0,
    }, timeout=300)
    print("chat:     ", reply["choices"][0]["message"]["content"].strip())

    # 3. structured output: the answer must match SMOKE_SCHEMA
    reply = _post(f"{url}/v1/chat/completions", {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "Extract concepts. Copy each quote exactly from the text."},
            {"role": "user", "content": SMOKE_PASSAGE},
        ],
        "temperature": 0,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "found", "schema": SMOKE_SCHEMA}},
    }, timeout=300)
    content = reply["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    exact = [c["quote"] in SMOKE_PASSAGE for c in parsed["candidates"]]
    print("json:     ", content)
    print("quotes copied exactly:", exact, "| usage:", reply["usage"])
