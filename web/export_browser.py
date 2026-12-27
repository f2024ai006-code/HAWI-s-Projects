"""Repack the pinned ResNet-18 tensors. Run from the repository root."""
import json, sys
from pathlib import Path
from hashlib import sha256
import numpy as np
sys.path.insert(0, str(Path('app').resolve()))
from local_cpu import parameters
out=Path("browser-models")
out.mkdir(exist_ok=True)
for crop in ('paddy','mango'):
    meta,layers,fc,bias=parameters(crop)
    parts=[]
    # Channel-last features, eight adjacent output channels per dot product.
    for i in sorted(layers):
        w,b,k=layers[i]
        cout=w.shape[0]
        parts.extend([w.reshape(cout//8,8,-1,k,k).transpose(0,3,4,2,1),b])
    parts.extend([fc,bias])
    f=out/(crop+'.bin')
    with f.open('wb') as stream:
        for part in parts:
            stream.write(np.asarray(part,dtype='<f4').tobytes())
    info=dict(labels=meta['labels'],mean=meta['mean'],std=meta['std'],
              source=meta['sha256'],bytes=f.stat().st_size,sha256=sha256(f.read_bytes()).hexdigest())
    (out/(crop+'.json')).write_text(json.dumps(info,indent=2),encoding='utf8')
    print(crop,info['bytes'],info['sha256'])
