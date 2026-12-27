"""Shrinks a GLB for the web by capping texture size and packing normals.  Usage: python3 tools/shrink_glb.py in.glb out.glb"""
import json,struct,sys,io
from PIL import Image
d=open(sys.argv[1],'rb').read();n=struct.unpack('<I',d[12:16])[0];j=json.loads(d[20:20+n]);b=d[28+n:]
views=[b[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']] for v in j['bufferViews']]
before=after=0
# normals: 12 bytes of floats -> 4 bytes (KHR_mesh_quantization)
use=[a.get('bufferView') for a in j['accessors']]
for i in {p['attributes']['NORMAL'] for m in j['meshes'] for p in m['primitives'] if 'NORMAL' in p['attributes']}:
    a=j['accessors'][i];v=a['bufferView'];bv=j['bufferViews'][v]
    if a['componentType']!=5126 or use.count(v)!=1 or a.get('byteOffset',0) or bv.get('byteStride',12)!=12:continue
    q=bytearray()
    for n3 in struct.iter_unpack('<3f',views[v][:a['count']*12]):q+=struct.pack('<3bx',*[max(-127,min(127,round(c*127))) for c in n3])
    views[v]=bytes(q);bv['byteStride']=4;a.update(componentType=5120,normalized=True);a.pop('min',None);a.pop('max',None)
for k in('extensionsUsed','extensionsRequired'):j[k]=sorted(set(j.get(k,[]))|{'KHR_mesh_quantization'})
for im in j.get('images',[]):
    raw=views[im['bufferView']];p=Image.open(io.BytesIO(raw));before+=len(raw)
    lim=1024 if max(p.size)>=2048 else 256
    if max(p.size)>lim:p=p.resize((max(1,p.width*lim//max(p.size)),max(1,p.height*lim//max(p.size))),Image.LANCZOS)
    o=io.BytesIO();alpha=p.mode in('RGBA','LA') and p.getchannel('A').getextrema()[0]<255
    if alpha:p.save(o,'PNG',optimize=True);mime='image/png'
    else:p.convert('RGB').save(o,'JPEG',quality=86);mime='image/jpeg'
    if len(o.getvalue())<len(raw):views[im['bufferView']]=o.getvalue();im['mimeType']=mime
    after+=len(views[im['bufferView']])
out=bytearray()
for v,data in zip(j['bufferViews'],views):
    while len(out)%4:out.append(0)
    v['byteOffset']=len(out);v['byteLength']=len(data);out+=data
while len(out)%4:out.append(0)
j['buffers'][0]['byteLength']=len(out)
js=json.dumps(j,separators=(',',':')).encode();js+=b' '*(-len(js)%4)
open(sys.argv[2],'wb').write(struct.pack('<4sII',b'glTF',2,28+len(js)+len(out))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(out),b'BIN\0')+out)
print('images',before>>10,'->',after>>10,'KB; file',len(d)>>10,'->',(28+len(js)+len(out))>>10,'KB')
