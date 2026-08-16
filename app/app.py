"""Gradio demo app for the VL-JEPA@Scale-Down reproduction.

Four tabs over the shared inference utilities in vljepa/demo.py:

  1. Captioning (image understanding)          -- vljepa/demo.describe
  2. Open-vocabulary classification            -- vljepa/demo.rank_texts
  3. Retrieval (image <-> text)                -- vljepa/demo.rank_texts
  4. Semantic streaming (event-driven captions)-- vljepa/demo.stream_descriptions

Model loading:
  * default: the scaled-down model (configs/train_vljepa_small.yaml) with the
    trained checkpoint pointed at by `--ckpt-dir`;
  * with `--official`: the gated delong-chen/VL-JEPA checkpoint via
    transformers (requires an accepted HF license + HF_TOKEN). The official
    path currently supports captioning only.

Run (Colab, after training):
    python app/app.py --ckpt-dir runtime/checkpoints_vljepa
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml

import gradio as gr

from vljepa import demo

DEFAULT_CONFIG = "configs/train_vljepa_small.yaml"


# --------------------------------------------------------------------------- #
# Model + tokenizer loading
# --------------------------------------------------------------------------- #
def build_tokenizer():
    try:
        from transformers import RobertaTokenizerFast

        return RobertaTokenizerFast.from_pretrained("roberta-base")
    except Exception as exc:  # offline or missing model -> ids only
        print(f"[app] tokenizer unavailable ({exc}); returning token ids")
        return None


def load_scaled_down(config, ckpt_dir, device):
    from scripts.evaluate import build_model
    from vljepa.train_utils import load_checkpoint

    cfg = yaml.safe_load(open(config))
    model = build_model(cfg, device, "vljepa")
    if ckpt_dir:
        load_checkpoint(model, None, ckpt_dir)
    model.eval()
    return cfg, model, "vljepa"


def load_official(device, dtype):
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(
        "delong-chen/VL-JEPA", torch_dtype=dtype, device_map=device
    )
    processor = AutoProcessor.from_pretrained("delong-chen/VL-JEPA")
    return model, processor


def load_model(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    if args.official:
        if not os.environ.get("HF_TOKEN"):
            raise SystemExit("[app] --official requires HF_TOKEN (accepted "
                             "delong-chen/VL-JEPA license).")
        print(f"[app] loading official VL-JEPA on {device}")
        model, processor = load_official(device, dtype)
        return {"mode": "official", "model": model, "processor": processor,
                "device": device, "dtype": dtype, "tokenizer": None}

    print(f"[app] loading scaled-down VL-JEPA on {device}")
    cfg, model, model_type = load_scaled_down(args.config, args.ckpt_dir, device)
    tokenizer = build_tokenizer()
    from vljepa.data.vision_encoder import make_image_transform

    transform = make_image_transform(cfg["vision"]["img_size"])
    return {"mode": "scaled", "model": model, "model_type": model_type,
            "tokenizer": tokenizer, "transform": transform,
            "device": device, "dtype": dtype, "config": cfg}


# --------------------------------------------------------------------------- #
# Preprocessing: PIL -> [C, 1, H, W]
# --------------------------------------------------------------------------- #
def preprocess(app, image):
    from vljepa.data.vision_encoder import pil_to_vjepa_tensor

    tensor = pil_to_vjepa_tensor(image, app["transform"])
    return tensor.to(app["device"], app["dtype"])


# --------------------------------------------------------------------------- #
# Tab callbacks
# --------------------------------------------------------------------------- #
def tab_caption(app):
    def run(image, n_targets):
        if image is None:
            return "upload an image first"
        if app["mode"] == "official":
            out = app["model"].generate(
                **app["processor"](image, return_tensors="pt").to(app["device"]),
                max_new_tokens=64,
            )
            return app["processor"].decode(out[0], skip_special_tokens=True)
        x = preprocess(app, image)
        with torch.no_grad():
            return demo.describe(app["model"], app["model_type"], x,
                                 n_targets=n_targets, tokenizer=app["tokenizer"])

    return run


def tab_open_vocab(app):
    def run(image, classes, k):
        if image is None:
            return "upload an image first"
        if app["mode"] == "official":
            return "open-vocabulary classification is only available for the scaled-down model"
        if app["tokenizer"] is None:
            return "tokenizer unavailable (offline) - cannot rank text classes"
        cands = [c.strip() for c in classes.split(",") if c.strip()][:k]
        if not cands:
            return "enter at least one class"
        enc = app["tokenizer"](cands, padding="max_length", truncation=True,
                               max_length=64, return_tensors="pt")
        x = preprocess(app, image)
        with torch.no_grad():
            order, scores = demo.rank_texts(
                app["model"], x, enc["input_ids"], enc["attention_mask"])
        return [(cands[i], float(scores[j]))
                for j, i in enumerate(order[: len(cands)])]

    return run


def tab_retrieval(app):
    def run(image, texts, k):
        if image is None:
            return "upload an image first"
        if app["mode"] == "official":
            return "retrieval is only available for the scaled-down model"
        if app["tokenizer"] is None:
            return "tokenizer unavailable (offline) - cannot rank texts"
        cands = [t.strip() for t in texts.splitlines() if t.strip()][:k]
        if not cands:
            return "enter at least one candidate text"
        enc = app["tokenizer"](cands, padding="max_length", truncation=True,
                               max_length=64, return_tensors="pt")
        x = preprocess(app, image)
        with torch.no_grad():
            order, scores = demo.rank_texts(
                app["model"], x, enc["input_ids"], enc["attention_mask"])
        return [(cands[i], float(scores[j]))
                for j, i in enumerate(order[: len(cands)])]

    return run


def tab_streaming(app):
    def run(video, threshold, n_targets, max_frames):
        if app["mode"] == "official":
            return "semantic streaming is only available for the scaled-down model"
        if app["model_type"] != "vljepa":
            return "semantic streaming requires the VL-JEPA model (not the baseline)"
        import cv2

        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            return "could not open video"
        frames, n = [], int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames)
        step = max(1, n // max_frames)
        t = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if t % step == 0:
                frames.append((t, frame))
            t += 1
        cap.release()

        def to_pil(frame):
            from PIL import Image

            return Image.fromarray(frame[:, :, ::-1])  # BGR -> RGB

        prepared = [(t, preprocess(app, to_pil(f))) for t, f in frames]
        with torch.no_grad():
            events = demo.stream_descriptions(
                app["model"], [x for _, x in prepared],
                threshold=threshold, n_targets=n_targets,
                tokenizer=app["tokenizer"])
        out = []
        for t, desc in events:
            out.append((prepared[t][0], desc))
        if not out:
            return "no events - try a lower threshold"
        return out

    return run


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def build_ui(app):
    with gr.Blocks(title="VL-JEPA@Scale-Down Demo") as ui:
        gr.Markdown(
            "# VL-JEPA@Scale-Down\n"
            "Latent-space text prediction on commodity hardware. "
            f"Model: **{app['mode']}** ({app['device']})."
        )

        with gr.Tab("Captioning"):
            gr.Markdown("Describe an image with the VL-JEPA cross-modal predictor.")
            with gr.Row():
                img1 = gr.Image(type="pil", label="Image")
                out1 = gr.Textbox(label="Caption")
            n1 = gr.Slider(1, 16, value=8, step=1, label="Number of predicted targets N")
            gr.Button("Describe").click(
                tab_caption(app), inputs=[img1, n1], outputs=out1)

        with gr.Tab("Open-vocabulary classification"):
            gr.Markdown("Classify an image against any text prompts (no fixed label set).")
            with gr.Row():
                img2 = gr.Image(type="pil", label="Image")
                out2 = gr.Dataframe(headers=["class", "score"], label="Top-k classes")
            classes = gr.Textbox(
                value="a cat, a dog, a car, a beach, a mountain",
                label="Candidate classes (comma-separated)")
            k2 = gr.Slider(1, 20, value=5, step=1, label="k")
            gr.Button("Classify").click(
                tab_open_vocab(app), inputs=[img2, classes, k2], outputs=out2)

        with gr.Tab("Retrieval"):
            gr.Markdown("Rank arbitrary candidate texts against an image.")
            with gr.Row():
                img3 = gr.Image(type="pil", label="Image")
                out3 = gr.Dataframe(headers=["text", "score"], label="Ranked texts")
            texts = gr.Textbox(
                value="a red car on the road\na cat sleeping\npeople at the beach",
                label="Candidate texts (one per line)")
            k3 = gr.Slider(1, 20, value=5, step=1, label="k")
            gr.Button("Rank").click(
                tab_retrieval(app), inputs=[img3, texts, k3], outputs=out3)

        with gr.Tab("Semantic streaming"):
            gr.Markdown(
                "Video -> event-driven captions. A caption is decoded **only** when "
                "the predicted embedding changes enough, so static scenes emit one "
                "event instead of per-frame output.")
            with gr.Row():
                vid = gr.Video(label="Video")
                out4 = gr.Dataframe(headers=["frame", "description"],
                                    label="Semantic events")
            thresh = gr.Slider(0.05, 1.0, value=0.2, step=0.01,
                               label="Similarity threshold (lower = more events)")
            n4 = gr.Slider(1, 16, value=8, step=1, label="Number of predicted targets N")
            maxf = gr.Slider(10, 300, value=100, step=10,
                             label="Max frames to analyze")
            gr.Button("Stream").click(
                tab_streaming(app), inputs=[vid, thresh, n4, maxf], outputs=out4)

    return ui


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--ckpt-dir", default="runtime/checkpoints_vljepa",
                        help="dir containing latest.pt of the scaled-down model")
    parser.add_argument("--official", action="store_true",
                        help="load the gated official VL-JEPA checkpoint (needs HF_TOKEN)")
    parser.add_argument("--share", action="store_true",
                        help="create a public link (gradio --share)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = load_model(args)
    ui = build_ui(app)
    ui.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
