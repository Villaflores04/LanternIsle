# Usage: python3 tools/shrink_whisperwood.py whisperwood_map.glb models/whisperwood.glb
# Re-encodes PNG textures over 1 MB as JPEG (quality 95, no chroma subsampling) at the same size. Geometry is untouched.
import sys, io, json, struct
from PIL import Image
d = open(sys.argv[1], 'rb').read()
n = struct.unpack('<I', d[12:16])[0]
js = json.loads(d[20:20+n]); b = d[20+n+8:]
views = js['bufferViews']
blobs = [b[v.get('byteOffset', 0):v.get('byteOffset', 0)+v['byteLength']] for v in views]
for im in js.get('images', []):
    i = im['bufferView']
    if len(blobs[i]) < 1_000_000 or im['mimeType'] != 'image/png': continue
    pic = Image.open(io.BytesIO(blobs[i]))
    if pic.mode == 'RGBA' and pic.getextrema()[3][0] < 255: continue
    o = io.BytesIO(); pic.convert('RGB').save(o, 'JPEG', quality=95, subsampling=0, optimize=True)
    print(im.get('name'), pic.size, len(blobs[i]), '->', len(o.getvalue()))
    blobs[i] = o.getvalue(); im['mimeType'] = 'image/jpeg'
out = bytearray()
for v, x in zip(views, blobs):
    out += b'\0' * (-len(out) % 4); v['byteOffset'] = len(out); v['byteLength'] = len(x); out += x
out += b'\0' * (-len(out) % 4); js['buffers'][0]['byteLength'] = len(out)
j = json.dumps(js, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
open(sys.argv[2], 'wb').write(struct.pack('<III', 0x46546C67, 2, 28+len(j)+len(out)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(out), 0x004E4942) + out)
