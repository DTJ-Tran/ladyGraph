"""Modal App — SGLang host for Cloudflare/clef-flash with GPU snapshot cold-start.

Model: Cloudflare/clef-flash (Qwen3.5-9B Joint Schema backbone).
Runtime: lmsysorg/sglang:dev-clef (Cloudflare-recommended SGLang build).
Endpoint: POST /v1/systemone

GPU snapshotting ref: https://modal.com/docs/examples/sglang_snapshot
Model card ref:       https://huggingface.co/Cloudflare/clef-flash
SGLang decision docs: https://docs.sglang.io/docs/supported-models/decision_models

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COLD-START BEHAVIOUR
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  First boot  → startup() loads weights (~23s) → warmup → sleep() → SNAPSHOT TAKEN
  Restore     → wake_up() reloads GPU from CPU backup in ~10-20s (vs ~2 min raw load)
  Idle >5 min → container scales down; next request restores from snapshot

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ENDPOINT: POST /v1/systemone
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Single forward pass — no text generation, output_tokens is always 0.

REQUEST BODY
  {
    "model":  "Cloudflare/clef-flash",          // required, must match served name
    "state":  "<string | object>",               // text or JSON describing the situation
    "images": ["data:image/jpeg;base64,<b64>"],  // optional list of data-URL images
    "questions": {
      "<question_id>": {
        "type":         "choice" | "score" | "noul",
        "instructions": "<string>",              // what to decide (optional)
        "criteria":     <see per-type below>
      }
    }
  }

QUESTION TYPES & CRITERIA FORMAT
  choice  → criteria: { "<option_id>": "<description or null>", ... }
            returns: choice (str), probabilities (dict), confidence (float)

  score   → criteria: ["<level 0 (lowest)>", "<level 1>", ..., "<level N>"]
            returns: score (float, probability-weighted mean index),
                     legend (dict index→label), probabilities (dict), confidence

  noul    → criteria: omit, or { "true": "<desc>", "false": "<desc>" }
            returns: noul (float, P(true)), confidence (float)

RESPONSE BODY
  {
    "model":   "Cloudflare/clef-flash",
    "answers": {
      "<question_id>": {
        "type":          "choice" | "score" | "noul",
        "choice":        "<option_id>",        // choice only
        "score":         1.85,                 // score only
        "legend":        {"0": "low", ...},    // score only
        "noul":          0.03,                 // noul only
        "probabilities": { ... },
        "confidence":    0.91
      }
    },
    "usage": { "input_tokens": 557, "output_tokens": 0 }
  }

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
USAGE EXAMPLES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# 1. Text-only — ticket routing
# (CLEF_URL is the base URL printed by the deploy command)
curl "$CLEF_URL/v1/systemone" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Cloudflare/clef-flash",
    "state": "My Stripe integration keeps failing. Please help ASAP.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {
          "billing":   "Payments, invoices, refunds",
          "technical": "Bugs, outages, integrations",
          "security":  "Account access or data breach"
        }
      },
      "urgency": {
        "type": "noul",
        "instructions": "Does this require a reply within the hour?"
      },
      "severity": {
        "type": "score",
        "instructions": "How severe is the customer impact?",
        "criteria": ["minor inconvenience", "workflow blocked", "revenue impacted", "service down"]
      }
    }
  }'

# 2. Vision — product condition check (base64 image)
PYTHON:
  import base64, os, requests
  from PIL import Image
  import io

  img = Image.open("photo.jpg")
  img.thumbnail((1024, 1024))          # clef-flash caps at 1024×1024
  buf = io.BytesIO()
  img.save(buf, "JPEG", quality=90)
  b64 = base64.b64encode(buf.getvalue()).decode()

  resp = requests.post(
      os.environ["CLEF_URL"] + "/v1/systemone",
      json={
          "model": "Cloudflare/clef-flash",
          "state": "Customer return — item arrived damaged.",
          "images": [f"data:image/jpeg;base64,{b64}"],
          "questions": {
              "damaged": {
                  "type": "noul",
                  "instructions": "Is the item visibly damaged?"
              },
              "damage_level": {
                  "type": "score",
                  "instructions": "How severe is the damage?",
                  "criteria": ["none", "cosmetic", "functional", "destroyed"]
              },
              "category": {
                  "type": "choice",
                  "instructions": "What kind of item is this?",
                  "criteria": {
                      "electronics": "phones, laptops, cables",
                      "furniture":   "chairs, tables, sofas",
                      "clothing":    "shirts, shoes, bags",
                      "other":       "anything else"
                  }
              }
          }
      }
  )
  print(resp.json()["answers"])

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DEPLOY & OPS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Deploy:      modal deploy jev_deploy/deploy_clef_sglang.py
  Logs:        modal app logs clef-sglang
  Dashboard:   open the clef-sglang app in your Modal dashboard
  Health:      GET /health  → 200 OK when ready
"""

from __future__ import annotations

import subprocess
import time

import modal

MINUTES = 60
SGLANG_PORT = 30000
MODEL_NAME = "Cloudflare/clef-flash"
N_GPU = 1
HF_SECRET_NAME = "huggingface"

# /hf-cache is empty in the image — avoids "cannot mount on non-empty path" error
# (lmsysorg/sglang:dev-clef pre-populates /root/.cache/huggingface).
HF_CACHE = "/hf-cache"

sglang_image = (
    modal.Image.from_registry("lmsysorg/sglang:dev-clef")
    .entrypoint([])
    .env({
        "HF_HOME": HF_CACHE,
        "HF_XET_HIGH_PERFORMANCE": "1",
        # keep inductor single-threaded so snapshot is deterministic
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    })
)

hf_cache_vol = modal.Volume.from_name("vllm-hf-cache", create_if_missing=True)

app = modal.App(name="clef-sglang")


# ── lifecycle helpers ──────────────────────────────────────────────────────────

def _wait_ready(process: subprocess.Popen, timeout: int = 5 * MINUTES) -> None:
    """Poll GET /health until SGLang reports 200 or the process dies."""
    import requests
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if process.poll() is not None:
                raise RuntimeError(f"SGLang process exited with code {process.returncode}")
            requests.get(f"http://127.0.0.1:{SGLANG_PORT}/health", timeout=2).raise_for_status()
            return
        except Exception:
            time.sleep(1)
    raise TimeoutError(f"SGLang not ready within {timeout}s")


def _warmup() -> None:
    """Fire two cheap /v1/systemone requests to compile CUDA graphs before snapshot."""
    import requests
    payload = {
        "model": MODEL_NAME,
        "state": "warmup",
        "questions": {"ok": {"type": "noul", "instructions": "warmup"}},
    }
    for _ in range(2):
        try:
            requests.post(
                f"http://127.0.0.1:{SGLANG_PORT}/v1/systemone",
                json=payload, timeout=30,
            ).raise_for_status()
        except Exception:
            pass


def _sleep() -> None:
    """POST /release_memory_occupation — SGLang offloads GPU tensors to CPU.
    Must be called before Modal takes the GPU snapshot.
    """
    import requests
    requests.post(
        f"http://127.0.0.1:{SGLANG_PORT}/release_memory_occupation", json={},
    ).raise_for_status()


def _wake_up() -> None:
    """POST /resume_memory_occupation — reloads GPU tensors from CPU backup.
    Called automatically on every restore from snapshot (~10-20s vs ~2min cold load).
    """
    import requests
    requests.post(
        f"http://127.0.0.1:{SGLANG_PORT}/resume_memory_occupation", json={},
    ).raise_for_status()


# ── app class ──────────────────────────────────────────────────────────────────

@app.cls(
    image=sglang_image,
    gpu="A100",                # clef-flash needs ≥40 GB (weights ~17.8 GiB + mamba cache)
    scaledown_window=5 * MINUTES,
    timeout=10 * MINUTES,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    max_containers=3,
    volumes={HF_CACHE: hf_cache_vol},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
@modal.concurrent(target_inputs=10, max_inputs=100)
class ClefFlash:

    @modal.enter(snap=True)
    def startup(self) -> None:
        """First cold start only: load model → warmup → sleep → snapshot captured.

        SGLang flags:
          --enable-memory-saver       lets SGLang release/resume GPU memory on demand
          --enable-weights-cpu-backup copies weights to CPU RAM before sleep() so they
                                      survive the snapshot and restore instantly
        """
        cmd = [
            "python", "-m", "sglang.launch_server",
            "--model-path", MODEL_NAME,
            "--host", "0.0.0.0",
            "--port", str(SGLANG_PORT),
            "--tp", str(N_GPU),
            "--trust-remote-code",
            "--max-running-requests", "8",
            "--enable-memory-saver",
            "--enable-weights-cpu-backup",
        ]
        print("Starting SGLang (clef-flash):", *cmd, flush=True)
        self.process = subprocess.Popen(cmd)
        _wait_ready(self.process)
        print("SGLang ready — warming up CUDA graphs...", flush=True)
        _warmup()
        print("Warm-up done — releasing GPU for snapshot.", flush=True)
        _sleep()

    @modal.enter(snap=False)
    def wake_up(self) -> None:
        """Every restore from GPU snapshot: reload weights from CPU → GPU in ~10-20s."""
        print("Restoring from GPU snapshot — resuming memory occupation...", flush=True)
        _wake_up()
        print("GPU memory resumed, ready to serve.", flush=True)

    @modal.web_server(port=SGLANG_PORT, startup_timeout=10 * MINUTES)
    def serve(self) -> None:
        """Exposes the SGLang HTTP server. All routes (including /v1/systemone) are
        proxied directly — no additional routing layer needed.
        """
        pass

    @modal.exit()
    def stop(self) -> None:
        """Gracefully terminate the SGLang subprocess on container shutdown."""
        self.process.terminate()
