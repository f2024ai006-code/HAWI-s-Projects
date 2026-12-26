"""HAWI crop classification. Reference inference using the Week 3 TorchScript exports."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import json, os
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import resnet18

HASH = {"paddy":"7bf17bb8b922023bb962a499af80aaa174af6382c7cb0ce65bc627fc0dcf4bca",
        "mango":"bda4234d6f282370567d8dcc98f4d07d5f79d7421af96614c7e4bc0e4a83fbca"}
torch.set_num_threads(2)

@lru_cache(maxsize=2)
def load_model(root, crop):
    folder = Path(root) / crop
    info = json.loads((folder / "inference.json").read_text(encoding="utf8"))
    weights = folder / "week4.pt"
    if sha256(weights.read_bytes()).hexdigest() != HASH[crop] or info['sha256'] != HASH[crop]:
        raise ValueError("Wrong or corrupted Week 3 model")
    net = torch.jit.load(str(weights), map_location="cpu").eval()
    # This eager copy exposes the last feature map for class activation mapping.
    layers = list(resnet18(weights=None).children())[:-2]
    model = nn.Sequential(nn.Sequential(*layers), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                          nn.Dropout(.3), nn.Linear(512, len(info["labels"])))
    model.load_state_dict(net.state_dict(), strict=True)
    return net, model.eval(), info

def preprocess(image, meta):
    image = ImageOps.exif_transpose(image).convert("RGB")
    padded = ImageOps.pad(image, (128,128), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(padded)).permute(2,0,1).float()[None] / 255
    x = (x - torch.tensor(meta["mean"])[None,:,None,None]) / torch.tensor(meta["std"])[None,:,None,None]
    return padded, x

def predict(image, crop, root):
    """Receive a PIL image and a crop, return the label, confidence, top three and Grad-CAM."""
    if crop not in HASH or image is None:
        raise ValueError("Choose the crop and provide an image.")
    if min(image.size)<32 or image.width*image.height>16000000:
        raise ValueError("Use an image between 32 pixels per side and 16 megapixels.")
    model, eager, meta = load_model(str(root), crop)
    padded, x = preprocess(image, meta)
    with torch.no_grad():
        logits = model(x)
        features = eager[0](x)
        torch.testing.assert_close(eager[1:](features), logits, atol=1e-4, rtol=1e-4)
        prob,idx = logits.softmax(1)[0].topk(3)
        top = {meta["labels"][i]:float(score) for i,score in zip(idx.tolist(),prob.tolist())}
        # Global average pooling and a linear head give constant gradients per channel.
        cam = (features[0] * eager[-1].weight[idx[0],:,None,None]).sum(0).relu()
        cam = nn.functional.interpolate(cam[None,None], size=128, mode='bilinear',align_corners=False)[0,0]
        cam = (cam / cam.max().clamp_min(1e-9)).numpy()[...,None]
        overlay = np.asarray(padded)*(1-.60*cam) + np.array([255,133,22])*.60*cam
    return next(iter(top)), float(prob[0]), top, Image.fromarray(overlay.astype('uint8'))

def launch(root, share=False):
    import gradio as gr
    def identify(crop, photo):
        if photo is None:
            raise gr.Error("Upload one clear image first.")
        try:
            label, probability, top, heatmap = predict(photo, crop.lower(), root)
        except (ValueError, OSError) as err:
            raise gr.Error(str(err)) from err
        return f"### {label}  ·  {probability:.1%} model confidence", top, heatmap
    with gr.Blocks(title="HAWI | Crop varieties", analytics_enabled=False, delete_cache=(3600,3600)) as ui:
        gr.Markdown("# HAWI  /  Crop varieties\nIdentify one paddy grain or mango from a photograph. Choose the crop first.")
        with gr.Row():
            with gr.Column():
                crop = gr.Radio(["Paddy","Mango"],value="Paddy",label="Crop")
                image = gr.Image(type="pil",label="Single grain or fruit",sources=["upload"],height=280)
                button = gr.Button("Predict variety",variant="primary")
            with gr.Column():
                result = gr.Markdown("### Choose a photograph to begin")
                scores = gr.Label(num_top_classes=3,label="Top predictions")
                heat = gr.Image(type="pil",label="Grad-CAM · orange marks supporting regions",height=220)
        button.click(identify,inputs=[crop,image],outputs=[result,scores,heat],api_name="predict")
        def clear():
            return "### Press Predict variety to update the result", None, None
        for control in (crop, image):
            control.change(clear, outputs=[result,scores,heat], queue=False)
        gr.Markdown("**Research demonstration.** A model score is not a guarantee. Unrelated images still receive a label. Only upload crop photographs without private details. Do not use for seed certification or trade.")
    return ui.launch(share=share,show_error=False,server_port=int(os.getenv("PORT","7860")),max_file_size="10mb")

if __name__ == "__main__":
    models = Path(__file__).resolve().parent / "models"
    if not all((models / c / "week4.pt").is_file() for c in HASH):
        from get_models import prepare
        prepare()
    launch(models)

