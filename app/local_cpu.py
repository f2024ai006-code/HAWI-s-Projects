"""Small CPU server for offline demonstrations. Only accepts the two pinned exports.
Uses NumPy to evaluate the same ResNet-18 tensor operations. No pickle execution.
Run python app/local_cpu.py and go to http://127.0.0.1:7860
"""
from pathlib import Path
import base64, io, json, os, zipfile
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
HASH = {"paddy":"7bf17bb8b922023bb962a499af80aaa174af6382c7cb0ce65bc627fc0dcf4bca",
        "mango":"bda4234d6f282370567d8dcc98f4d07d5f79d7421af96614c7e4bc0e4a83fbca"}
STAGES = [(6,64),(18,64),(30,128),(48,128),(60,256),(78,256),(90,512),(108,512)]


@lru_cache(maxsize=2)
def parameters(crop):
    root = HERE / "models" / crop
    meta = json.loads((root / "inference.json").read_text())
    raw = (root / "week4.pt").read_bytes()
    if sha256(raw).hexdigest() != HASH[crop] or meta["sha256"] != HASH[crop]:
        raise ValueError("Incorrect model. Restore the original Week 3 file.")
    conv = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        def tensor(i):
            return np.frombuffer(z.read("week4/data/" + str(i)), dtype="<f4")

        def layer(i, inputs, outputs, width):
            # Combine fixed batch-normalization statistics with convolution weights.
            gamma, beta, mean, variance = [tensor(i+j) for j in range(1,5)]
            scale = gamma / np.sqrt(variance + 1e-5)
            w = tensor(i).reshape(outputs, inputs*width**2) * scale[:,None]
            conv[i] = w, (beta - mean*scale)[:,None], width
        layer(0,3,64,7)
        cin = 64
        for i, cout in STAGES:
            layer(i, cin, cout, 3)
            layer(i+6, cout, cout, 3)
            if cin != cout:
                layer(i+12, cin, cout, 1)
            cin = cout
        return meta, conv, tensor(120).reshape(len(meta['labels']),512), tensor(121)


def patches(x,k,stride):
    p = k//2
    if p:
        x = np.pad(x,((0,0),(p,p),(p,p)))
    return np.lib.stride_tricks.sliding_window_view(x,(k,k),axis=(1,2))[:,::stride,::stride]


def predict(image, crop):
    if crop not in HASH or min(image.size)<32 or image.width*image.height>16_000_000:
        raise ValueError("Choose one crop and a 32-pixel to 16-megapixel photo.")
    meta, weights, fc, bias = parameters(crop)
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    pad = ImageOps.pad(rgb,(128,128),Image.Resampling.BILINEAR)
    x = np.asarray(pad,dtype=np.float32)/255
    x = ((x-np.array(meta['mean'],'f'))/np.array(meta['std'],'f')).transpose(2,0,1)

    def conv(i,z,stride=1):
        w,b,k = weights[i]
        tiles = patches(z,k,stride)
        c,h,v = tiles.shape[:3]
        flat = np.ascontiguousarray(tiles.transpose(0,3,4,1,2)).reshape(c*k*k,h*v)
        return (w @ flat + b).reshape(-1,h,v)

    x = patches(np.maximum(conv(0,x,2),0),3,2).max(axis=(3,4))
    for i, cout in STAGES:
        step = 2 if x.shape[0] != cout else 1
        residual = x if step==1 else conv(i+12,x,step)
        y = np.maximum(conv(i,x,step),0)
        x = np.maximum(residual + conv(i+6,y),0)
    logits = fc @ x.mean(axis=(1,2)) + bias
    prob = np.exp(logits-logits.max())
    prob /= prob.sum()
    order = np.argsort(-prob)[:3]
    scores = {meta["labels"][j]:float(prob[j]) for j in order}
    cam = np.maximum(fc[order[0]] @ x.reshape(512,-1),0).reshape(4,4)
    mask = np.asarray(Image.fromarray(cam).resize((128,128),Image.Resampling.BILINEAR))
    a = .6*mask[...,None]/max(mask.max(),1e-9)
    heat = Image.fromarray((np.asarray(pad)*(1-a)+np.array([255,133,22])*a).astype('uint8'))
    return next(iter(scores)), float(prob[order[0]]), scores, heat


class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime, code=200):
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.send((HERE/"index.html").read_bytes(),"text/html; charset=utf-8")

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/predict":
            return self.send_error(404)
        try:
            crop = parse_qs(url.query).get("crop",[""])[0]
            size = int(self.headers.get("Content-Length",0))
            if not 0 < size <= 10_000_000:
                raise ValueError("Invalid file size")
            with Image.open(io.BytesIO(self.rfile.read(size)),formats=("JPEG","PNG","WEBP")) as src:
                label,score,top,heat = predict(src,crop)
            buf = io.BytesIO()
            heat.save(buf,"PNG")
            data = dict(label=label,score=score,top=top,cam=base64.b64encode(buf.getvalue()).decode())
            self.send(json.dumps(data).encode(),"application/json")
        except (ValueError,OSError,Image.DecompressionBombError):
            self.send(b'{"error":"Select a valid JPG, PNG or WebP under 10 MB and 16 MP."}',"application/json",400)


if __name__=="__main__":
    port = int(os.getenv("PORT","7860"))
    print(f"Open http://127.0.0.1:{port}",flush=True)
    ThreadingHTTPServer(("127.0.0.1",port),Handler).serve_forever()

