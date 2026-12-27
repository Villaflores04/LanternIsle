"""Sharpens the village ground: restores the ground textures from the full-size model, gives the outer forest ground
the same grass blades as the village and matches its colour where the two meet.
Usage: python3 tools/ground_textures.py original.glb models/village.glb"""
import json,struct,sys,io
import numpy as np
from PIL import Image,ImageFilter
def load(path):
    d=open(path,'rb').read();n=struct.unpack('<I',d[12:16])[0];j=json.loads(d[20:20+n]);b=d[28+n:]
    return j,[b[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']] for v in j['bufferViews']]
def view_of(j,name):
    m=next(m for m in j['materials'] if m['name']==name)
    return j['images'][j['textures'][m['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]
oj,ov=load(sys.argv[1]);j,views=load(sys.argv[2])
tex=lambda name:Image.open(io.BytesIO(ov[view_of(oj,name)['bufferView']])).convert('RGB')
def blur(a,r):return np.asarray(Image.fromarray(a.clip(0,255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)),float)
ground=tex('ground');G=np.asarray(ground,float)
# the plainest all-grass square of the village ground gives the blade detail
green=(G[:,:,1]>G[:,:,0]*1.15)&(G[:,:,1]>G[:,:,2]*1.3);S=384;best=None
for y in range(0,G.shape[0]-S,64):
    for x in range(0,G.shape[1]-S,64):
        s=green[y:y+S,x:x+S].mean()
        if best is None or s>best[0]:best=(s,x,y)
_,x,y=best;patch=G[y:y+S,x:x+S];detail=patch-blur(patch,7)
W,H=640,1728;K=(W/19.2)/(ground.width/54)
d=np.asarray(Image.fromarray((detail+128).clip(0,255).astype(np.uint8)).resize((round(S*K),)*2,Image.LANCZOS),float)-128
d=np.concatenate([np.concatenate([d,d[:,::-1]],1),np.concatenate([d[::-1],d[::-1,::-1]],1)],0)
d=np.tile(d,(H//d.shape[0]+1,W//d.shape[1]+1,1))[:H,:W]
low=blur(G,40)
def vill(x,z):  # village ground's local colour at map points
    px=((x+2)/54*(ground.width-1)).clip(0,ground.width-1).astype(int);py=((z+2)/29.5*(ground.height-1)).clip(0,ground.height-1).astype(int)
    return low[py,px]
out={}
for name,x0,edge in(('forest_west',-18,1.2),('forest_east',48.8,48.8)):
    F=np.asarray(tex(name).resize((W,H),Image.BICUBIC),float)
    if name=='forest_east':  # the path starts a few pixels in: carry it to the edge so it joins the village path
        path=F[:,14,0]>F[:,14,1]*1.05;F[path,:14]=F[path,14:15]
    mask=((F[:,:,1]>F[:,:,0]*1.1)&(F[:,:,1]>F[:,:,2]*1.2))[:,:,None]
    xs=x0+(np.arange(W)+.5)/W*19.2;zs=-16+(np.arange(H)+.5)/H*57
    col=min(max(int((edge-x0)/19.2*W),0),W-1)
    gain=vill(np.full(H,edge),zs)/np.maximum(blur(F,40)[:,col],1)
    w=(1-np.abs(xs-edge)/6).clip(0,1)[None,:]*((zs+2)/1.0).clip(0,1)[:,None]*((24-zs)/2).clip(0,1)[:,None]
    F=F*(1+(gain[:,None,:]-1)*w[:,:,None]*mask)
    out[name]=Image.fromarray((F+d*mask).clip(0,255).astype(np.uint8))
out['ground']=ground.resize((2048,round(ground.height*2048/ground.width)),Image.LANCZOS)
for name,img in out.items():
    o=io.BytesIO();img.save(o,'JPEG',quality=84);im=view_of(j,name);views[im['bufferView']]=o.getvalue();im['mimeType']='image/jpeg'
    print(name,img.size,len(o.getvalue())//1024,'KB')
buf=bytearray()
for v,data in zip(j['bufferViews'],views):
    while len(buf)%4:buf.append(0)
    v['byteOffset']=len(buf);v['byteLength']=len(data);buf+=data
while len(buf)%4:buf.append(0)
j['buffers'][0]['byteLength']=len(buf)
js=json.dumps(j,separators=(',',':')).encode();js+=b' '*(-len(js)%4)
open(sys.argv[2],'wb').write(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
