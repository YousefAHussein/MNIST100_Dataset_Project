import base64
import io
import os

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel
from scipy.ndimage import center_of_mass

from model import load_model

WEIGHTS_PATH = "best_model.pth"

MODEL = None
DEVICE = torch.device("cpu")
LOAD_ERROR = None

if os.path.exists(WEIGHTS_PATH):
    try:
        MODEL, DEVICE = load_model(WEIGHTS_PATH)
    except Exception as exc:
        LOAD_ERROR = f"Failed to load `{WEIGHTS_PATH}`: {exc}"
else:
    LOAD_ERROR = (
        f"`{WEIGHTS_PATH}` not found in the project root. "
        "Running in preview-only mode — add `best_model.pth` to enable live predictions."
    )

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


class PredictRequest(BaseModel):
    left: str = ""
    right: str = ""


def decode_data_url(data_url: str) -> np.ndarray | None:
    """Decode a base64 PNG data URL into a [0, 1] float32 grayscale array (white strokes on black)."""
    if not data_url:
        return None
    if "," in data_url:
        _, b64_data = data_url.split(",", 1)
    else:
        b64_data = data_url

    raw_bytes = base64.b64decode(b64_data)
    img = Image.open(io.BytesIO(raw_bytes)).convert("L")
    gray = np.asarray(img, dtype=np.float32) / 255.0

    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(border) > 0.5:
        gray = 1.0 - gray

    return np.clip(gray, 0.0, 1.0).astype(np.float32)


def preprocess_digit(gray: np.ndarray | None) -> np.ndarray | None:
    """Crop to stroke bbox, resize to fit 20x20 preserving aspect ratio, and center by center-of-mass on 28x28."""
    if gray is None:
        return None

    mask = gray > 0.05
    if int(mask.sum()) < 4:
        return None

    ys, xs = np.where(mask)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    crop = gray[y_min:y_max, x_min:x_max]

    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    pil_crop = Image.fromarray((crop * 255.0).astype(np.uint8), mode="L")
    resized = (
        np.asarray(
            pil_crop.resize((new_w, new_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )

    cy, cx = center_of_mass(resized)
    if np.isnan(cy) or np.isnan(cx):
        cy, cx = new_h / 2.0, new_w / 2.0

    top = int(round(14.0 - cy))
    left = int(round(14.0 - cx))
    top = max(0, min(28 - new_h, top))
    left = max(0, min(28 - new_w, left))

    canvas = np.zeros((28, 28), dtype=np.float32)
    canvas[top : top + new_h, left : left + new_w] = resized
    return np.clip(canvas, 0.0, 1.0)


def make_preview_b64(combined: np.ndarray, scale: int = 6) -> str:
    """Upscale 28x56 grayscale array with nearest-neighbor, add cyan divider at x=28, and return PNG data URL."""
    uint8_img = (np.clip(combined, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([uint8_img, uint8_img, uint8_img], axis=-1)
    pil_img = Image.fromarray(rgb, mode="RGB").resize(
        (56 * scale, 28 * scale), Image.Resampling.NEAREST
    )
    preview = np.asarray(pil_img, dtype=np.uint8).copy()
    mid = 28 * scale
    preview[:, mid - 1 : mid + 1] = np.array([56, 189, 248], dtype=np.uint8)

    buf = io.BytesIO()
    Image.fromarray(preview, mode="RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@app.post("/predict")
def predict_endpoint(payload: PredictRequest):
    left_digit = preprocess_digit(decode_data_url(payload.left))
    right_digit = preprocess_digit(decode_data_url(payload.right))

    left_vis = left_digit if left_digit is not None else np.zeros((28, 28), dtype=np.float32)
    right_vis = right_digit if right_digit is not None else np.zeros((28, 28), dtype=np.float32)
    combined = np.concatenate([left_vis, right_vis], axis=1)
    preview_url = make_preview_b64(combined)

    if left_digit is None and right_digit is None:
        return {
            "status": "incomplete",
            "message": "Draw a digit in both canvases to predict (00–99).",
            "prediction": "--",
            "confidence": 0.0,
            "top5": [],
            "preview": preview_url,
        }
    if left_digit is None:
        return {
            "status": "incomplete",
            "message": "Draw the Left Digit (Tens) to complete the 2-digit number.",
            "prediction": "--",
            "confidence": 0.0,
            "top5": [],
            "preview": preview_url,
        }
    if right_digit is None:
        return {
            "status": "incomplete",
            "message": "Draw the Right Digit (Ones) to complete the 2-digit number.",
            "prediction": "--",
            "confidence": 0.0,
            "top5": [],
            "preview": preview_url,
        }

    if MODEL is None:
        return {
            "status": "missing_weights",
            "message": "Model weights missing — preview ready.",
            "prediction": "??",
            "confidence": 0.0,
            "top5": [],
            "preview": preview_url,
        }

    tensor = torch.from_numpy(combined).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
    with torch.no_grad():
        logits = MODEL(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()

    top_probs, top_indices = torch.topk(probs, k=5)
    best_idx = int(top_indices[0].item())
    best_conf = round(float(top_probs[0].item()) * 100.0, 2)
    top5 = [
        {"label": f"{int(idx.item()):02d}", "prob": float(p.item())}
        for idx, p in zip(top_indices, top_probs)
    ]

    return {
        "status": "ok",
        "message": f"Confidence: {best_conf:.1f}%",
        "prediction": f"{best_idx:02d}",
        "confidence": best_conf,
        "top5": top5,
        "preview": preview_url,
    }


def render_html() -> str:
    warning_html = (
        f'<div class="warn-banner">&#9888;&#65039; {LOAD_ERROR}</div>' if LOAD_ERROR else ""
    )
    blank_preview = make_preview_b64(np.zeros((28, 56), dtype=np.float32))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MNIST100 — ResNet18 Demo</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: #0b0f19;
      color: #f8fafc;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      min-height: 100vh;
    }}
    .page {{
      max-width: 1040px;
      margin: 0 auto;
      padding: 18px 24px 20px;
    }}
    .header {{
      text-align: center;
      margin-bottom: 16px;
    }}
    .header h1 {{
      font-size: 1.5rem;
      font-weight: 700;
      margin: 0 0 5px;
      letter-spacing: -0.01em;
    }}
    .header p {{
      font-size: 0.92rem;
      color: #94a3b8;
      margin: 0;
    }}
    .warn-banner {{
      background: rgba(245, 158, 11, 0.14);
      border: 1px solid rgba(245, 158, 11, 0.45);
      color: #fcd34d;
      border-radius: 10px;
      padding: 8px 14px;
      font-size: 0.88rem;
      margin-bottom: 14px;
      text-align: center;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1.18fr 0.92fr;
      gap: 20px;
      align-items: start;
    }}
    .card {{
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 14px;
      padding: 16px;
    }}
    .pads-row {{
      display: flex;
      gap: 16px;
      justify-content: center;
      user-select: none;
      -webkit-user-select: none;
    }}
    .pad-col {{
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 8px;
    }}
    .pad-label {{
      font-size: 0.84rem;
      font-weight: 600;
      color: #cbd5e1;
      letter-spacing: 0.02em;
    }}
    canvas.digit-pad {{
      width: 260px;
      height: 260px;
      background: #000000;
      border: 1.5px solid #334155;
      border-radius: 12px;
      cursor: crosshair;
      touch-action: none;
      display: block;
      transition: border-color 0.15s ease;
    }}
    canvas.digit-pad:hover, canvas.digit-pad.active {{
      border-color: #38bdf8;
    }}
    .btn-row {{
      display: flex;
      margin-top: 16px;
    }}
    button {{
      border: none;
      border-radius: 10px;
      padding: 11px 16px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.08s ease, background-color 0.15s ease;
    }}
    button:active {{ transform: scale(0.98); }}
    .btn-clear {{
      width: 100%;
      background: #1e293b;
      color: #e2e8f0;
      border: 1px solid #334155;
    }}
    .btn-clear:hover {{ background: #334155; }}
    .right-stack {{
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .pred-card {{
      text-align: center;
      padding: 14px 16px;
    }}
    .pred-kicker {{
      font-size: 0.72rem;
      letter-spacing: 0.12em;
      color: #94a3b8;
      font-weight: 600;
    }}
    .pred-value {{
      font-size: 3.5rem;
      line-height: 1.05;
      font-weight: 800;
      color: #38bdf8;
      margin: 4px 0;
      font-variant-numeric: tabular-nums;
    }}
    .pred-sub {{
      font-size: 0.86rem;
      color: #cbd5e1;
      min-height: 1.2em;
    }}
    .section-title {{
      font-size: 0.84rem;
      font-weight: 600;
      color: #cbd5e1;
      margin: 0 0 10px;
    }}
    .top5-list {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      min-height: 132px;
      justify-content: center;
    }}
    .top5-empty {{
      color: #64748b;
      font-size: 0.84rem;
      text-align: center;
    }}
    .top5-row {{
      display: grid;
      grid-template-columns: 28px 1fr 48px;
      align-items: center;
      gap: 10px;
      font-size: 0.86rem;
    }}
    .top5-digit {{
      font-weight: 700;
      color: #f8fafc;
      font-variant-numeric: tabular-nums;
    }}
    .bar-track {{
      height: 10px;
      background: #1e293b;
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      background: linear-gradient(90deg, #0284c7, #38bdf8);
      border-radius: 999px;
      transition: width 0.2s ease;
    }}
    .top5-pct {{
      text-align: right;
      color: #94a3b8;
      font-variant-numeric: tabular-nums;
    }}
    .preview-wrap {{
      display: flex;
      justify-content: center;
      background: #000000;
      border: 1px solid #1f2937;
      border-radius: 10px;
      padding: 8px;
    }}
    .preview-img {{
      width: 280px;
      height: 140px;
      image-rendering: pixelated;
      display: block;
    }}
    @media (max-width: 900px) {{
      .grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <div class="header">
      <h1> 100-Class Handwritten Digit Classifier </h1>
      <p> Draw a 2-digit number (00–99) in the canvases below to see predictions </p>
    </div>
    {warning_html}
    <div class="grid">
      <div class="card">
        <div class="pads-row">
          <div class="pad-col">
            <span class="pad-label">Left Digit (Tens)</span>
            <canvas id="leftCanvas" class="digit-pad" width="260" height="260"></canvas>
          </div>
          <div class="pad-col">
            <span class="pad-label">Right Digit (Ones)</span>
            <canvas id="rightCanvas" class="digit-pad" width="260" height="260"></canvas>
          </div>
        </div>
        <div class="btn-row">
          <button id="clearBtn" class="btn-clear" type="button">Clear</button>
        </div>
      </div>

      <div class="right-stack">
        <div class="card pred-card">
          <div class="pred-kicker">PREDICTED NUMBER</div>
          <div id="predValue" class="pred-value">--</div>
          <div id="predSub" class="pred-sub">Draw a digit in both canvases to predict (00–99).</div>
        </div>

        <div class="card">
          <h3 class="section-title">Top-5 Predictions</h3>
          <div id="top5List" class="top5-list">
            <div class="top5-empty">No predictions yet</div>
          </div>
        </div>

        <div class="card">
          <h3 class="section-title">Preprocessed Model Input (28&times;56)</h3>
          <div class="preview-wrap">
            <img id="previewImg" class="preview-img" src="{blank_preview}" alt="28x56 preprocessed input" />
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const BLANK_PREVIEW = "{blank_preview}";
    const predValueEl = document.getElementById("predValue");
    const predSubEl = document.getElementById("predSub");
    const top5ListEl = document.getElementById("top5List");
    const previewImgEl = document.getElementById("previewImg");

    let predictTimer = null;

    function setupCanvas(id) {{
      const canvas = document.getElementById(id);
      const ctx = canvas.getContext("2d");
      let drawing = false;
      let hasStroke = false;

      function reset() {{
        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        hasStroke = false;
      }}

      function getPos(e) {{
        const rect = canvas.getBoundingClientRect();
        return {{
          x: (e.clientX - rect.left) * (canvas.width / rect.width),
          y: (e.clientY - rect.top) * (canvas.height / rect.height),
        }};
      }}

      function startDraw(e) {{
        e.preventDefault();
        canvas.setPointerCapture(e.pointerId);
        drawing = true;
        hasStroke = true;
        canvas.classList.add("active");
        const pos = getPos(e);
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 20;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(pos.x, pos.y);
        ctx.lineTo(pos.x + 0.01, pos.y + 0.01);
        ctx.stroke();
      }}

      function moveDraw(e) {{
        if (!drawing) return;
        e.preventDefault();
        const pos = getPos(e);
        ctx.lineTo(pos.x, pos.y);
        ctx.stroke();
      }}

      function endDraw(e) {{
        if (!drawing) return;
        drawing = false;
        canvas.classList.remove("active");
        if (leftPad.hasStroke() && rightPad.hasStroke()) {{
          schedulePredict();
        }}
      }}

      canvas.addEventListener("pointerdown", startDraw);
      canvas.addEventListener("pointermove", moveDraw);
      canvas.addEventListener("pointerup", endDraw);
      canvas.addEventListener("pointercancel", endDraw);
      canvas.addEventListener("pointerleave", endDraw);

      reset();
      return {{
        canvas,
        reset,
        hasStroke: () => hasStroke,
        toDataURL: () => canvas.toDataURL("image/png"),
      }};
    }}

    const leftPad = setupCanvas("leftCanvas");
    const rightPad = setupCanvas("rightCanvas");

    function schedulePredict() {{
      if (predictTimer) clearTimeout(predictTimer);
      predictTimer = setTimeout(runPredict, 120);
    }}

    function renderTop5(items) {{
      if (!items || items.length === 0) {{
        top5ListEl.innerHTML = '<div class="top5-empty">No predictions yet</div>';
        return;
      }}
      top5ListEl.innerHTML = items
        .map((item) => {{
          const pct = (item.prob * 100).toFixed(1);
          return `
            <div class="top5-row">
              <span class="top5-digit">${{item.label}}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${{pct}}%"></div></div>
              <span class="top5-pct">${{pct}}%</span>
            </div>
          `;
        }})
        .join("");
    }}

    async function runPredict() {{
      try {{
        const res = await fetch("/predict", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            left: leftPad.toDataURL(),
            right: rightPad.toDataURL(),
          }}),
        }});
        if (!res.ok) return;
        const data = await res.json();
        predValueEl.textContent = data.prediction;
        if (data.status === "ok" && data.top5 && data.top5.length > 0) {{
          const topPct = (data.top5[0].prob * 100).toFixed(1);
          predSubEl.textContent = `Confidence: ${{topPct}}%`;
        }} else {{
          predSubEl.textContent = data.message;
        }}
        previewImgEl.src = data.preview;
        renderTop5(data.top5);
      }} catch (err) {{
        predSubEl.textContent = "Prediction request failed.";
      }}
    }}

    document.getElementById("clearBtn").addEventListener("click", () => {{
      if (predictTimer) clearTimeout(predictTimer);
      leftPad.reset();
      rightPad.reset();
      predValueEl.textContent = "--";
      predSubEl.textContent = "Draw a digit in both canvases to predict (00–99).";
      previewImgEl.src = BLANK_PREVIEW;
      renderTop5([]);
    }});
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=render_html())


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)
