"""Check H1 -> front arithmetic on T4's pinned AgentX 1017 captures."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def bf16(x):
    raw = x.view(np.uint32)
    return ((raw + 0x7fff + ((raw >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def check(a, b):
    x = a.astype(np.float64).reshape(-1)
    y = b.astype(np.float64).reshape(-1)
    finite = bool(np.isfinite(x).all() and np.isfinite(y).all())
    norm = np.linalg.norm(x)
    rel = float(np.linalg.norm(x-y)/norm)
    cos = float(np.dot(x, y)/(norm*np.linalg.norm(y)))
    assert finite and rel <= 1e-4 and cos >= .99999, (finite, rel, cos)
    return dict(finite=finite, rel_l2=rel, cosine=cos, different=int((x != y).sum()), elements=len(x))


def gate_roundtrip(x):
    # The loader unpacks BF16 to the even halves of 32-bit lanes.
    # Both encoders see the rounded value before computing amax.
    bf = bf16(x)
    recovered = ((bf.view(np.uint32) >> 16).astype('<u2').astype('<u4') << 16).view('<f4')
    def encode(values):
        g = values.reshape(-1, 32)
        maximum = np.maximum(np.abs(g).max(axis=1, keepdims=True), np.float32(1e-4))
        scale = maximum * np.float32(1 / 448)
        code = (scale.view(np.uint32) + 8388607) >> 23
        reciprocal = ((254-code) << 23).view(np.float32)
        return code, np.clip(g * reciprocal, -448, 448)
    old, new = encode(bf), encode(recovered)
    assert np.array_equal(bf.view(np.uint32), recovered.view(np.uint32))
    assert all(np.array_equal(a,b) for a,b in zip(old,new))
    return dict(normalized=check(bf,recovered), e8m0=check(old[0],new[0]),
                before_fp8=check(old[1],new[1]))


def test(path):
    prov = json.loads((path / 'provenance.json').read_text())
    manifest = json.loads(Path(prov['cache_manifest']).read_text())
    assert prov['position'] == 16384 and prov['rows'] == 8 and prov['rank'] == 0
    for k in ('prompt_sha256', 'checkpoint_index', 'position'):
        assert prov[k] == manifest[k]
    assert hashlib.sha256(Path(prov['capture']).read_bytes()).hexdigest() == prov['capture_sha256']
    pinned = {str(Path(l.split()[1])): l.split()[0] for l in (path.parent/'artifacts.sha256').read_text().splitlines()}
    def read(name, dtype):
        file = folder/name
        assert hashlib.sha256(file.read_bytes()).hexdigest() == pinned[str(file.relative_to(path.parent))]
        return np.fromfile(file, dtype)
    results = []
    for layer in prov['layers']:
        folder = path / f'layer{layer:02d}'
        post = read('h1_post.bin', '<f4').reshape(8,4,5120)
        pre = read('h1_pre.bin', '<f4').reshape(8,4,1)
        gain = (read('attn_norm_weight.bin', '<u2').astype(np.uint32) << 16).view(np.float32)
        def collapse(x, p):
            a,b,c,d = (x*p).transpose(1,0,2)
            return (a+b)+(c+d)
        def inv(s):
            return (1/np.sqrt(s.sum(1) * np.float32(1/5120) + np.float32(1e-20)))[:,None]
        ref = collapse(post, pre)
        ss = np.zeros((8,64), np.float32)
        for panel in np.split(ref, 80, axis=1):
            ss += panel * panel
        reference = inv(ss)
        z = np.empty_like(ref)
        sums = np.empty_like(ss)
        visited = np.zeros((8,64), np.uint8)
        for lane in range(64):
            r = lane % 4 * 2
            c = lane // 4 * 320
            t = collapse(post[r:r+2,:,c:c+320], pre[r:r+2])
            z[r:r+2,c:c+320] = t
            sq = (t*t).reshape(2,5,64)
            parts = np.concatenate((sq[:,:3],sq[:,3:4]+sq[:,4:]),axis=1)
            i = lane // 4 * 4
            sums[r:r+2,i:i+4] = parts.sum(2)
            visited[r:r+2,i:i+4] += 1
        assert np.all(visited == 1)
        val = inv(sums)
        results.append(dict(layer=layer, gate_roundtrip=gate_roundtrip(z*val*gain), contracted=check(ref,z), rms_inv=check(reference,val),
                            before_bf16=check(ref*reference*gain,z*val*gain),
                            norm_bf16=check(bf16(ref*reference*gain),bf16(z*val*gain))))
    return {'scope':'CPU lane math only. NumPy sums are not a hardware VCADD simulation.',
            'provenance': prov, 'results':results}


def check_captured_bf16(path):
    info = json.loads((path/'provenance.json').read_text())
    cache = json.loads(Path(info['cache_manifest']).read_text())
    for field in ('position','prompt_sha256','checkpoint_index'):
        assert info[field] == cache[field]
    assert info['position']==16384 and info['rank']==0 and info['rows']==8
    pinned = {str(Path(l.split()[1])):l.split()[0] for l in
              (path.parent/'artifacts.sha256').read_text().splitlines()}
    out = []
    for layer in info['layers']:
        f = path / f'layer{layer:02d}' / 'captured_attention_norm.bin'
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        assert digest == pinned[str(f.relative_to(path.parent))]
        data = (np.fromfile(f,'<u2').astype('<u4') << 16).view('<f4').reshape(8,5120)
        out.append(dict(layer=layer,sha256=digest,metrics=gate_roundtrip(data)))
    return dict(scope='1017 T4 captured BF16 only, through scale and pre-FP8. No Gate logits or device timing.',
                inputs=str(path),checkpoint=info['checkpoint_index'],results=out)


if __name__ == '__main__':
    if sys.argv[1] == '--captured-bf16':
        print(json.dumps(check_captured_bf16(Path(sys.argv[2])), indent=2))
    else:
        print(json.dumps(test(Path(sys.argv[1])), indent=2))
