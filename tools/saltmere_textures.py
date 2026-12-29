#!/usr/bin/env python3
"""Colour the Blender Saltmere export with the Lantern Village ground and grass.
usage: saltmere_textures.py saltmere_raw.glb lantern_village_v8.glb out.glb"""
import json,struct,io,sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.interpolate import griddata
rng=np.random.default_rng(7)

def load(p):
    d=open(p,'rb').read();n=struct.unpack('<I',d[12:16])[0];return json.loads(d[20:20+n]),d[28+n:]
CT={5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'};NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def acc(j,b,i):
    a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];t=np.dtype(CT[a['componentType']]);k=NC[a['type']]
    st=v.get('byteStride') or t.itemsize*k;o=v.get('byteOffset',0)+a.get('byteOffset',0)
    raw=np.frombuffer(b,np.uint8,(a['count']-1)*st+t.itemsize*k,o)
    rows=np.stack([raw[q*st:q*st+t.itemsize*k] for q in range(a['count'])])
    return rows.view(t).reshape(a['count'],k).copy()
def mat(n):
    x,y,z,w=n.get('rotation',[0,0,0,1])
    R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    M=np.eye(4);M[:3,:3]=R*np.array(n.get('scale',[1,1,1]));M[:3,3]=n.get('translation',[0,0,0]);return M
def walk(j):
    def rec(i,P):
        M=P@mat(j['nodes'][i]);yield j['nodes'][i],M
        for c in j['nodes'][i].get('children',[]): yield from rec(c,M)
    for r in j['scenes'][j.get('scene',0)]['nodes']: yield from rec(r,np.eye(4))

src,vil,out=sys.argv[1:4]
J,B=load(src);V,VB=load(vil)
extra=[]  # new binary blocks, appended as bufferViews
def add_view(raw):
    J['bufferViews'].append({'buffer':0,'byteLength':len(raw),'_new':raw});return len(J['bufferViews'])-1
def add_acc(arr,typ,ct,minmax=False):
    arr=np.ascontiguousarray(arr,CT[ct]);a={'bufferView':add_view(arr.tobytes()),'componentType':ct,'count':len(arr),'type':typ}
    if minmax: a['min']=arr.min(0).tolist();a['max']=arr.max(0).tolist()
    J['accessors'].append(a);return len(J['accessors'])-1

# ---------- village ground samples ----------
def vil_image(name):
    m=next(m for m in V['materials'] if m['name']==name);t=m['pbrMetallicRoughness']['baseColorTexture']
    im=V['images'][V['textures'][t['index']]['source']];v=V['bufferViews'][im['bufferView']]
    o=v.get('byteOffset',0);return np.asarray(Image.open(io.BytesIO(VB[o:o+v['byteLength']])).convert('RGB'),np.float32)
G=vil_image('ground')
grass_src=G[0:560,1150:2150]
soil_src=G[760:980,2140:2440]
SAND=np.array([238,214,150],np.float32);WET=np.array([194,157,105],np.float32)

def quilt(src,H,W,cell):
    """cover H x W with feathered random crops of src"""
    acc_=np.zeros((H,W,3),np.float32);wt=np.zeros((H,W,1),np.float32)
    s=min(cell,src.shape[0],src.shape[1]);ramp=np.clip(np.minimum(np.arange(s),np.arange(s)[::-1])/(s*.22),.001,1)
    mask=np.minimum.outer(ramp,ramp).astype(np.float32)[...,None]**2;step=int(s*.68)
    for y in range(-step//2,H,step):
        for x in range(-step//2,W,step):
            sy=rng.integers(0,src.shape[0]-s+1);sx=rng.integers(0,src.shape[1]-s+1);c=src[sy:sy+s,sx:sx+s]
            if rng.random()<.5: c=c[:,::-1]
            y0,x0=max(y,0),max(x,0);y1,x1=min(y+s,H),min(x+s,W)
            if y1<=y0 or x1<=x0: continue
            m=mask[y0-y:y1-y,x0-x:x1-x];acc_[y0:y1,x0:x1]+=c[y0-y:y1-y,x0-x:x1-x]*m;wt[y0:y1,x0:x1]+=m
    return acc_/wt

# ---------- Saltmere ground shape ----------
ground=[(n,M) for n,M in walk(J) if 'mesh' in n and 'Ground' in n['name']]
pts=np.vstack([acc(J,B,J['meshes'][n['mesh']]['primitives'][0]['attributes']['POSITION'])@M[:3,:3].T+M[:3,3] for n,M in ground])
PATHS=[(3,28,19.3,19.9),(12,13,19.5,23),(9,16,9.3,10),(15.6,16.6,9.5,19.5),(24.2,25,3,10),(16,25,9.3,10)]

def noise(X,Z,scale,seed):
    n=np.random.default_rng(seed).random((256,256)).astype(np.float32)
    return map_coordinates(n,[(Z/scale)%256,(X/scale)%256],order=3,mode='wrap')-.5
def smooth(a,b,v):
    t=np.clip((v-a)/(b-a),0,1);return (t*t*(3-2*t))[...,None]

def masks(X,Z):
    """X,Z world grids -> dirt amount, dirt rim, sand, sand rim, wet"""
    wx=X+noise(X,Z,.35,1)*.55+noise(X,Z,1.3,2)*.6;wz=Z+noise(X,Z,.35,3)*.55+noise(X,Z,1.3,4)*.6
    d=np.full(X.shape,9.,np.float32)
    for x0,x1,z0,z1 in PATHS:
        dx=np.maximum(np.maximum(x0-wx,wx-x1),0);dz=np.maximum(np.maximum(z0-wz,wz-z1),0)
        d=np.minimum(d,np.hypot(dx,dz))
    # trodden yards in front of the hut and under the wind pump
    for cx,cz,r in ((22.2,19.6,1.7),(9.8,8.2,1.6),(24.6,9.6,1.1)):
        d=np.minimum(d,np.maximum(np.hypot((wx-cx)*.8,wz-cz)-r,0))
    dirt=1-smooth(.06,.14,d);rim=smooth(.0,.03,d)*(1-smooth(.1,.24,d))
    shore=wz-18.4-noise(X,Z,3,5)*1.6
    sand=smooth(-.08,.08,shore);srim=smooth(-.45,-.05,shore)*(1-smooth(.5,1.3,shore))
    wet=smooth(-.1,.25,wz-22.4-noise(X,Z,2,6)*.8)
    return dirt,rim,sand,srim,wet

def bake(x0,x1,z0,z1,ppu):
    W,H=int((x1-x0)*ppu),int((z1-z0)*ppu)
    X,Z=np.meshgrid(x0+(np.arange(W)+.5)/ppu,z0+(np.arange(H)+.5)/ppu)
    k=ppu/57.
    def res(a): return a if k==1 else np.asarray(Image.fromarray(a.astype(np.uint8)).resize((int(a.shape[1]*k),int(a.shape[0]*k)),Image.LANCZOS),np.float32)
    grass=quilt(res(grass_src),H,W,int(430*k));soil=quilt(res(soil_src),H,W,int(200*k))
    detail=soil-gaussian_filter(soil,(7*k,7*k,0))
    dirt,rim,sand,srim,wet=masks(X,Z)
    sandc=SAND+detail*.85+(noise(X,Z,1.1,8)*14)[...,None]
    dry=np.array([214,180,122],np.float32)+detail
    sandc=sandc*(.45+.55*srim)+dry*(1-(.45+.55*srim))
    img=grass*(1-rim*.38)          # dark ragged edge where soil meets grass
    img=img*(1-sand)+soil*sand     # nothing green may show through under the beach
    img=img*(1-dirt)+soil*dirt
    img=img*(1-sand*(1-dirt*(1-srim)*.6))+sandc*(sand*(1-dirt*(1-srim)*.6))
    img=img*(1-wet)+(WET+detail*.7)*wet
    # pebbles along the path edges and on the beach
    cand=np.argwhere((rim[...,0]>.55)&(wet[...,0]<.1))
    beach=np.argwhere((sand[...,0]>.9)&(wet[...,0]<.5))
    spots=[c for c in cand[rng.choice(len(cand),min(len(cand),int(len(cand)/(ppu*ppu)*14)),replace=False)]] if len(cand) else []
    if len(beach): spots+=list(beach[rng.choice(len(beach),int(len(beach)/(ppu*ppu)*.7),replace=False)])
    for py,px in spots:
        r=rng.uniform(.04,.085)*ppu;n=int(r*2)+2
        y0,x0_=py-n,px-n
        if y0<0 or x0_<0 or py+n>=H or px+n>=W: continue
        yy,xx=np.mgrid[-n:n+1,-n:n+1].astype(np.float32);e=lambda ox,oy:np.clip((1-np.hypot((xx-ox)/r,(yy-oy)/(r*.75)))*r,0,1)[...,None]
        patch=img[y0:py+n+1,x0_:px+n+1];col=np.array([[178,150,112],[196,172,136],[150,126,96]][rng.integers(3)],np.float32)
        patch*=1-e(r*.25,r*.35)*.35
        body=e(0,0);patch[:]=patch*(1-body)+col*body
        hi=e(-r*.25,-r*.25)*np.clip(1-np.hypot(xx+r*.3,yy+r*.3)/(r*.8),0,1)[...,None]
        patch+=hi*55
    return Image.fromarray(np.clip(img,0,255).astype(np.uint8))

def material(name,img):
    f=io.BytesIO();img.save(f,'JPEG',quality=92,subsampling=0)
    J['images'].append({'bufferView':add_view(f.getvalue()),'mimeType':'image/jpeg','name':name})
    J.setdefault('samplers',[{}]).append({'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071})
    J['textures'].append({'source':len(J['images'])-1,'sampler':len(J['samplers'])-1})
    J['materials'].append({'name':name,'pbrMetallicRoughness':{'baseColorTexture':{'index':len(J['textures'])-1},'metallicFactor':0,'roughnessFactor':.95}})
    return len(J['materials'])-1

MAIN=(3.5,30.5,2,25.0);FAR=(-4.5,38.5,-6,25.0)
mats={'main':material('salt_ground',bake(*MAIN,57)),'far':material('salt_ground_far',bake(*FAR,28))}
for n,M in ground:
    key='main' if n['name']=='Saltmere_Ground' else 'far';x0,x1,z0,z1=MAIN if key=='main' else FAR
    pr=J['meshes'][n['mesh']]['primitives'][0]
    P=acc(J,B,pr['attributes']['POSITION'])@M[:3,:3].T+M[:3,3]
    pr['attributes']['TEXCOORD_0']=add_acc(np.stack([(P[:,0]-x0)/(x1-x0),(P[:,2]-z0)/(z1-z0)],1),'VEC2',5126)
    pr['material']=mats[key]

# ---------- flat colours for the untextured kit ----------
lin=lambda h:[(((h>>s)&255)/255)**2.2 for s in (16,8,0)]+[1]
for m in J['materials']:
    for k,h in (('KIT_rock',0x9d9588),('KIT_wood',0x8a5a36),('HUT_wood_dark',0x5e3f28)):
        if m['name']==k: m['pbrMetallicRoughness']['baseColorFactor']=lin(h)

# ---------- rocks: warm stone tones, darker foot, moss on top ----------
rock=next(i for i,m in enumerate(J['materials']) if m['name']=='KIT_rock')
J['materials'][rock]['pbrMetallicRoughness']['baseColorFactor']=[1,1,1,1]
done=set()
for n,M in walk(J):
    if 'mesh' not in n or n['mesh'] in done: continue
    done.add(n['mesh'])
    for pr in J['meshes'][n['mesh']]['primitives']:
        if pr['material']!=rock: continue
        P=acc(J,B,pr['attributes']['POSITION'])@M[:3,:3].T+M[:3,3]
        N=acc(J,B,pr['attributes']['NORMAL'])@np.linalg.inv(M[:3,:3]);N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-9
        h=(P[:,1]-P[:,1].min())/(np.ptp(P[:,1])+1e-9)
        # one tone per facet, so the low-poly faces read clearly
        _,face=np.unique(np.round(N,2),axis=0,return_inverse=True);face=face.ravel()
        tones=np.array([[166,150,128],[150,140,126],[176,160,134],[140,128,116]],np.float32)
        col=tones[rng.integers(4,size=face.max()+1)[face]]*(.7+.38*h)[:,None]
        moss=np.clip((N[:,1]-.45)/.4,0,1)[:,None]*np.clip(h*2-.5,0,1)[:,None]
        col=col*(1-moss*.85)+np.array([108,150,70],np.float32)*moss*.85
        pr['attributes']['COLOR_0']=add_acc((np.clip(col,0,255)/255)**2.2,'VEC3',5126)

# ---------- grass: the village's own blade tufts ----------
tri={}
for n,M in walk(V):
    if 'mesh' not in n: continue
    for pr in V['meshes'][n['mesh']]['primitives']:
        nm=V['materials'][pr['material']]['name']
        if not nm.startswith('blade_'): continue
        P=acc(V,VB,pr['attributes']['POSITION']).astype(np.float32)@M[:3,:3].T+M[:3,3]
        I=acc(V,VB,pr['indices'])[:,0]
        tri.setdefault(nm,[]).append(P[I].reshape(-1,3,3))
tri={k:np.vstack(v) for k,v in tri.items()}
allT=np.vstack(list(tri.values()));names=np.concatenate([[k]*len(v) for k,v in tri.items()])
C=allT.mean(1)[:,[0,2]]
from scipy.spatial import cKDTree
tree=cKDTree(C);used=np.zeros(len(C),bool);tufts=[]
for i in rng.permutation(len(C)):
    if used[i]: continue
    ids=[q for q in tree.query_ball_point(C[i],.2) if not used[q]];used[ids]=True
    if 14<=len(ids)<=60: tufts.append(ids)
    if len(tufts)>=400: break
tufts=sorted(tufts,key=len,reverse=True)[20:28]
vmat={}
def village_mat(nm):
    if nm not in vmat:
        m=next(m for m in V['materials'] if m['name']==nm)
        J['materials'].append({'name':nm,'doubleSided':True,'pbrMetallicRoughness':m['pbrMetallicRoughness']});vmat[nm]=len(J['materials'])-1
    return vmat[nm]
variants=[]
for ids in tufts:
    T=allT[ids].copy();c=T.reshape(-1,3);base=np.array([c[:,0].mean(),c[:,1].min(),c[:,2].mean()]);T-=base
    prims=[]
    for nm in sorted(set(names[ids])):
        P=T[names[ids]==nm].reshape(-1,3);f=P.reshape(-1,3,3);N=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])
        N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-9;N=np.repeat(N,3,0)
        N=N*.35+np.array([0,.65,0]);N/=np.linalg.norm(N,axis=1,keepdims=True)  # lit like the lawn
        prims.append({'attributes':{'POSITION':add_acc(P,'VEC3',5126,True),'NORMAL':add_acc(N,'VEC3',5126)},'material':village_mat(nm)})
    J['meshes'].append({'name':'salt_tuft','primitives':prims});variants.append(len(J['meshes'])-1)

spot=[]
for n,M in walk(J):
    if n['name'].startswith('DR_Grass'): n['mesh']=variants[rng.integers(len(variants))];n['scale']=[float(rng.uniform(.95,1.3))]*3;spot.append(M[[0,2],3])
# extra tufts on open lawn
H=lambda x,z:float(np.nan_to_num(griddata(pts[:,[0,2]],pts[:,1],[(x,z)],method='linear'))[0])
keep=[(12,22,2.2),(22.2,21.5,3),(9.8,6.3,1.6),(14.8,24,3),(28,3,3),(20.5,14,4),(16.5,6,1.5),(16.5,12,1.5),(5.5,17.7,.8),(22,18,1),(7,17,1),(22,9,1)]
cx,cz=np.meshgrid(np.linspace(4,30,300),np.linspace(2.4,18,200));dirt,rim,sand,_,_=masks(cx,cz)
free=(dirt[...,0]+rim[...,0]+sand[...,0])<.02
for x,z,r in keep: free&=np.hypot(cx-x,cz-z)>r
cand=np.argwhere(free);added=0;S=J['scenes'][J.get('scene',0)]['nodes']
for q,r in cand[rng.permutation(len(cand))]:
    x,z=cx[q,r],cz[q,r]
    if any(np.hypot(x-a,z-b)<.75 for a,b in spot): continue
    for _ in range(rng.integers(1,4)):
        ox,oz=x+rng.uniform(-.3,.3),z+rng.uniform(-.3,.3);th=rng.uniform(0,3.14)
        J['nodes'].append({'name':'DR_Grass_x%03d'%added,'mesh':variants[rng.integers(len(variants))],'translation':[float(ox),H(ox,oz),float(oz)],
          'rotation':[0,float(np.sin(th)),0,float(np.cos(th))],'scale':[float(rng.uniform(.85,1.25))]*3});S.append(len(J['nodes'])-1);added+=1
    spot.append((x,z))
    if added>=260: break

# ---------- drop the painted sea and markers, pack only what is used ----------
for n in J['nodes']:
    if n.get('name','').startswith(('SEA_','BG_Sea','BL_Mark')): n.pop('mesh',None)
def remap(items,used):
    order=sorted(used);return [items[i] for i in order],{o:i for i,o in enumerate(order)}
J['meshes'],mm=remap(J['meshes'],{n['mesh'] for n in J['nodes'] if 'mesh' in n})
for n in J['nodes']:
    if 'mesh' in n: n['mesh']=mm[n['mesh']]
prims=[p for m in J['meshes'] for p in m['primitives']]
J['materials'],tm=remap(J['materials'],{p['material'] for p in prims})
for p in prims: p['material']=tm[p['material']]
ua={v for p in prims for v in p['attributes'].values()}|{p['indices'] for p in prims if 'indices' in p}
an=[s for a in J.get('animations',[]) for s in a['samplers']]
ua|={s[k] for s in an for k in ('input','output')}
J['accessors'],am=remap(J['accessors'],ua)
for p in prims:
    p['attributes']={k:am[v] for k,v in p['attributes'].items()}
    if 'indices' in p: p['indices']=am[p['indices']]
for s in an: s['input'],s['output']=am[s['input']],am[s['output']]
J['bufferViews'],vm=remap(J['bufferViews'],{a['bufferView'] for a in J['accessors']}|{i['bufferView'] for i in J['images']})
blob=bytearray()
for v in J['bufferViews']:
    o=v.get('byteOffset',0);raw=v.pop('_new',None)
    if raw is None: raw=B[o:o+v['byteLength']]
    while len(blob)%4: blob+=b'\0'
    v['byteOffset']=len(blob);blob+=raw
for x in J['accessors']+J['images']: x['bufferView']=vm[x['bufferView']]
while len(blob)%4: blob+=b'\0'
J['buffers']=[{'byteLength':len(blob)}]
js=json.dumps(J,separators=(',',':')).encode();js+=b' '*(-len(js)%4)
with open(out,'wb') as f:
    f.write(b'glTF'+struct.pack('<II',2,28+len(js)+len(blob))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(blob),b'BIN\0')+blob)
print('tufts',len(tufts),[len(t) for t in tufts],'extra',added,'size',(28+len(js)+len(blob))//1024,'KB')
