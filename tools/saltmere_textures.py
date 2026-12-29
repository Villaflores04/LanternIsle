#!/usr/bin/env python3
"""Colour the Blender Saltmere export with the Lantern Village ground and grass.
usage: saltmere_textures.py saltmere_raw.glb lantern_village_v8.glb out.glb"""
import json,struct,io,sys
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.interpolate import griddata
rng=np.random.default_rng(7)

def load(p):
    d=open(p,'rb').read();n=struct.unpack('<I',d[12:16])[0];return json.loads(d[20:20+n]),d[28+n:]
CT={5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'};NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def acc(j,b,i):
    a=j['accessors'][i];v=j['bufferViews'][a['bufferView']]
    if '_new' in v: b=v['_new']
    t=np.dtype(CT[a['componentType']]);k=NC[a['type']]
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
# the game walks on flat ground: flatten the hills, keep the beach slope, and lower whatever stood on them
H0=lambda x,z:float(max(0,np.nan_to_num(griddata(pts[:,[0,2]],pts[:,1],[(x,z)],method='linear'))[0]))
top=list(J['scenes'][J.get('scene',0)]['nodes'])
for i in top:
    node=J['nodes'][i];nm=node.get('name','')
    if 'Ground' in nm or nm.startswith(('SEA_','BG_Sea','HERO_Pump_Rotor')): continue
    t=list(node.get('translation',[0,0,0]));t[1]-=H0(t[0],t[2])+(.2 if nm=='HERO_Pier' else 0);node['translation']=[float(v) for v in t]
for n,M in ground:
    pr=J['meshes'][n['mesh']]['primitives'][0];L=acc(J,B,pr['attributes']['POSITION']).astype(float)
    P=L@M[:3,:3].T+M[:3,3];P[:,1]=np.where((P[:,2]>21.8)&(P[:,1]<0),P[:,1],0)
    L=(P-M[:3,3])@np.linalg.inv(M[:3,:3]).T
    pr['attributes']['POSITION']=add_acc(L,'VEC3',5126,True)
    nl=np.tile([0.,1.,0.],(len(L),1))@M[:3,:3];nl/=np.linalg.norm(nl,axis=1,keepdims=True)
    pr['attributes']['NORMAL']=add_acc(nl,'VEC3',5126)
_old=pts
pts=_old.copy();pts[:,1]=np.where((pts[:,2]>21.8)&(pts[:,1]<0),pts[:,1],0)

# routes (x, z) with half width: pier, wind pump, west exit, shrine road, Greyhaven arch, hut
PATHS=[(.62,[(12.5,22.6),(12.6,20),(13.5,17),(15.4,14),(16.1,11.6),(16,9.7)]),
       (.52,[(16,9.7),(13.6,9.8),(11.3,9),(9.9,7.6)]),
       (.5,[(-4.5,19.8),(3.5,19.4),(5.8,18.5),(8.2,17.2),(11,16.6),(13.6,17)]),
       (.56,[(16,9.7),(18.8,10),(21.8,9.2),(24.5,9.5)]),
       (.55,[(24.5,9.5),(25.7,7.2),(27.2,5.2),(27.8,3.2)]),
       (.48,[(24.5,9.5),(24.5,12),(24,15.4),(23.2,18),(22.2,20)])]
YARDS=[(22.2,19.9,1.05),(9.8,7.7,1.5),(27.8,3.9,1.05),(16,9.7,.95),(24.5,9.5,1.05),(13.6,17,.75)]
def spline(q,n=14):
    q=np.array(q,float);q=np.vstack([2*q[0]-q[1],q,2*q[-1]-q[-2]]);out=[]
    for i in range(1,len(q)-2):
        a,b,c,d=q[i-1:i+3]
        for t in np.linspace(0,1,n,endpoint=False):
            out.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    out.append(q[-2]);return np.array(out)

def noise(X,Z,scale,seed):
    n=np.random.default_rng(seed).random((256,256)).astype(np.float32)
    return map_coordinates(n,[(Z/scale)%256,(X/scale)%256],order=3,mode='wrap')-.5
def smooth(a,b,v):
    t=np.clip((v-a)/(b-a),0,1);return (t*t*(3-2*t))[...,None]

def path_sd(X,Z):
    """signed distance to the soil: negative on the path"""
    wx=X+noise(X,Z,.3,1)*.22+noise(X,Z,1.4,2)*.45;wz=Z+noise(X,Z,.3,3)*.22+noise(X,Z,1.4,4)*.45
    d=np.full(X.shape,9.,np.float32)
    for hw,q in PATHS:
        c=spline(q)
        for a,b in zip(c[:-1],c[1:]):
            v=b-a;L=v@v+1e-9;t=np.clip(((wx-a[0])*v[0]+(wz-a[1])*v[1])/L,0,1)
            d=np.minimum(d,np.hypot(wx-a[0]-t*v[0],wz-a[1]-t*v[1])-hw)
    for cx_,cz_,r in YARDS:  # rounded clearings that melt into the paths
        e=np.hypot((wx-cx_)*.85,wz-cz_)-r;h=np.clip(.5+.5*(d-e)/.4,0,1);d=d*(1-h)+e*h-.4*h*(1-h)
    return d.astype(np.float32)

def masks(X,Z):
    """X,Z world grids -> soil amount, grass-side rim, sand, sand rim, wet, soil distance"""
    d=path_sd(X,Z)
    dirt=1-smooth(-.02,.06,d);rim=smooth(-.03,.02,d)*(1-smooth(.05,.24,d))
    wx=X+noise(X,Z,.35,11)*.55;wz=Z+noise(X,Z,.35,13)*.55+noise(X,Z,1.3,14)*.6
    shore=wz-18.4-noise(X,Z,3,5)*1.6
    sand=smooth(-.08,.08,shore);srim=smooth(-.45,-.05,shore)*(1-smooth(.5,1.3,shore))
    wet=smooth(-.1,.25,wz-22.4-noise(X,Z,2,6)*.8)
    return dirt,rim,sand,srim,wet,d

def stones(layer,spots,ppu,lo,hi,cols,shadow=110):
    dr=ImageDraw.Draw(layer)
    for py,px in spots:
        r=rng.uniform(lo,hi)*ppu*2;x,y=px*2+rng.uniform(0,2),py*2+rng.uniform(0,2);sq=rng.uniform(.6,.85)
        col=np.array(cols[rng.integers(len(cols))])+rng.integers(-10,11)
        def oval(ox,oy,k,fill):
            dr.ellipse([x+ox-r*k,y+oy-r*k*sq,x+ox+r*k,y+oy+r*k*sq],fill=fill)
        oval(r*.3,r*.45,1.05,(92,62,34,shadow))
        oval(0,0,1,tuple(int(v) for v in col*.82)+(255,))
        oval(-r*.12,-r*.14,.78,tuple(int(v) for v in np.clip(col,0,255))+(255,))
        oval(-r*.3,-r*.3,.34,tuple(int(v) for v in np.clip(col*1.18+10,0,255))+(235,))

def pick(mask,per_unit2,ppu):
    c=np.argwhere(mask);n=min(len(c),int(len(c)/(ppu*ppu)*per_unit2))
    return c[rng.choice(len(c),n,replace=False)] if n else []

def bake(x0,x1,z0,z1,ppu):
    W,H=int((x1-x0)*ppu),int((z1-z0)*ppu)
    X,Z=np.meshgrid(x0+(np.arange(W)+.5)/ppu,z0+(np.arange(H)+.5)/ppu)
    k=ppu/57.
    def res(a): return np.asarray(Image.fromarray(a.astype(np.uint8)).resize((int(a.shape[1]*k),int(a.shape[0]*k)),Image.LANCZOS),np.float32)
    grass=quilt(res(grass_src),H,W,int(430*k));soil_s=quilt(res(soil_src),H,W,int(200*k))
    detail=soil_s-gaussian_filter(soil_s,(5*k,5*k,0))
    dirt,rim,sand,srim,wet,d=masks(X,Z)
    fine=gaussian_filter(rng.standard_normal((H,W)),.8).astype(np.float32)[...,None]
    # soil: painted light and dark patches, like the lawn, then grain
    C=lambda *c:np.array(c,np.float32)
    soil=np.ones((H,W,3),np.float32)*C(205,160,101)
    for scale,seed,a,b,col,amt in ((1.6,21,-.08,.2,C(228,190,128),.9),(.9,22,-.02,.24,C(176,128,78),.75),
                                   (.45,23,.02,.28,C(238,205,146),.6),(.22,24,.06,.32,C(160,114,70),.45)):
        t=smooth(a,b,noise(X,Z,scale,seed))*amt;soil=soil*(1-t)+col*t
    soil=soil+detail*.7+fine*13
    soil+=smooth(.08,.45,-d)*C(16,13,8)                       # worn, lighter middle
    north=path_sd(X,Z-.13)
    soil*=1-smooth(-.2,.02,d)*.2-smooth(-.06,.06,north)*dirt*.16   # sunk below the turf
    sandc=SAND+detail*.85+fine*6+(noise(X,Z,1.1,8)*14)[...,None]
    dry=C(214,180,122)+detail
    mix=.45+.55*srim;sandc=sandc*mix+dry*(1-mix)
    img=grass*(1-rim*.3)
    img=img*(1-sand)+soil*sand
    img=img*(1-dirt)+soil*dirt
    over=sand*(1-dirt*(1-srim)*.55)
    img=img*(1-over)+sandc*over
    img=img*(1-wet)+(C(*WET)+detail*.7)*wet
    base=Image.fromarray(np.clip(img,0,255).astype(np.uint8)).convert('RGBA')
    layer=Image.new('RGBA',(W*2,H*2),(0,0,0,0))
    path=(d<-.06)&(sand[...,0]<.6)
    stones(layer,pick(path,38,ppu),ppu,.012,.03,[(170,124,78),(232,198,142),(150,108,70)],80)      # crumbs
    stones(layer,pick(path,1.6,ppu),ppu,.045,.085,[(186,160,128),(206,184,150),(160,136,110)])      # pebbles
    stones(layer,pick((d>-.2)&(d<-.04)&(sand[...,0]<.6),5,ppu),ppu,.03,.07,[(178,152,120),(198,176,142),(150,128,102)])
    stones(layer,pick((sand[...,0]>.9)&(wet[...,0]<.5),.8,ppu),ppu,.03,.075,[(214,190,150),(188,166,134),(236,218,182)],70)
    # blades of grass leaning over the soil edge
    dr=ImageDraw.Draw(layer);gz,gx=np.gradient(d)
    edge=(np.abs(d-.03)<.03)&(sand[...,0]<.3)
    for py,px in pick(edge,330,ppu):
        g=np.array([gx[py,px],gz[py,px]]);g/=np.linalg.norm(g)+1e-9
        a=np.arctan2(-g[1],-g[0])+rng.uniform(-.8,.8);L=rng.uniform(.07,.19)*ppu*2;w=rng.uniform(.012,.022)*ppu*2
        o=np.array([px,py])*2+g*rng.uniform(0,.05)*ppu*2;v=np.array([np.cos(a),np.sin(a)]);u=np.array([-v[1],v[0]])
        oy,ox=int(np.clip(py+g[1]*.12*ppu,0,H-1)),int(np.clip(px+g[0]*.12*ppu,0,W-1))
        col=np.clip(grass[oy,ox]*rng.uniform(.8,1.25),0,255)
        dr.polygon([tuple(o+u*w+[2,4]),tuple(o+v*L+[2,4]),tuple(o-u*w+[2,4])],fill=(96,66,34,70))
        dr.polygon([tuple(o+u*w),tuple(o+v*L),tuple(o-u*w)],fill=tuple(int(c) for c in col)+(255,))
    base.alpha_composite(layer.resize((W,H),Image.LANCZOS))
    return base.convert('RGB')

def material(name,img):
    f=io.BytesIO();img.save(f,'JPEG',quality=92,subsampling=0)
    J['images'].append({'bufferView':add_view(f.getvalue()),'mimeType':'image/jpeg','name':name})
    J.setdefault('samplers',[{}]).append({'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071})
    J['textures'].append({'source':len(J['images'])-1,'sampler':len(J['samplers'])-1})
    J['materials'].append({'name':name,'pbrMetallicRoughness':{'baseColorTexture':{'index':len(J['textures'])-1},'metallicFactor':0,'roughnessFactor':.95}})
    return len(J['materials'])-1

MAIN=(3.5,30.5,2,25.0);FAR=(-4.5,38.5,-6,25.0)
mats={'main':material('salt_ground',bake(*MAIN,75)),'far':material('salt_ground_far',bake(*FAR,32))}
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
sd_at=lambda x,z:float(path_sd(np.array([[x]],np.float32),np.array([[z]],np.float32))[0,0])
for n,M in walk(J):
    if n['name'].startswith('DR_Grass') and sd_at(M[0,3],M[2,3])<.2: n.pop('mesh')
# extra tufts on open lawn
H=lambda x,z:float(np.nan_to_num(griddata(pts[:,[0,2]],pts[:,1],[(x,z)],method='linear'))[0])
keep=[(12,22,2.2),(22.2,21.5,3),(9.8,6.3,1.6),(14.8,24,3),(28,3,3),(20.5,14,4),(16.5,6,1.5),(16.5,12,1.5),(5.5,17.7,.8),(22,18,1),(7,17,1),(22,9,1)]
cx,cz=np.meshgrid(np.linspace(4,30,300),np.linspace(2.4,18,200));_,_,sand,_,_,d=masks(cx,cz)
free=(d>.35)&(sand[...,0]<.02)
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

# small tufts and the village's own stones along both sides of every path
S=J['scenes'][J.get('scene',0)]['nodes']
def place(name,mesh,x,y,z,sc):
    th=rng.uniform(0,3.14)
    J['nodes'].append({'name':name,'mesh':mesh,'translation':[float(x),float(y),float(z)],'rotation':[0,float(np.sin(th)),0,float(np.cos(th))],'scale':[float(sc)]*3});S.append(len(J['nodes'])-1)
rock_v=[]
st={}
for n,M in walk(V):
    if 'mesh' not in n: continue
    for pr in V['meshes'][n['mesh']]['primitives']:
        nm=V['materials'][pr['material']]['name']
        if nm not in ('stone_a','stone_b','stone_c'): continue
        P=acc(V,VB,pr['attributes']['POSITION']).astype(np.float32)@M[:3,:3].T+M[:3,3]
        st.setdefault(nm,[]).append(P[acc(V,VB,pr['indices'])[:,0]].reshape(-1,3,3))
for nm,v in sorted(st.items()):
    T=np.vstack(v);tr=cKDTree(T.mean(1));ids=tr.query_ball_point(T.mean(1)[len(T)//2],.13)
    Q=T[ids].reshape(-1,3);Q=Q-[Q[:,0].mean(),Q[:,1].min(),Q[:,2].mean()];f=Q.reshape(-1,3,3)
    N=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]);N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-9
    J['meshes'].append({'name':'salt_stone','primitives':[{'attributes':{'POSITION':add_acc(Q,'VEC3',5126,True),'NORMAL':add_acc(np.repeat(N,3,0),'VEC3',5126)},'material':village_mat(nm)}]})
    rock_v.append((len(J['meshes'])-1,float(max(np.ptp(Q[:,0]),np.ptp(Q[:,2])))))
ex,ez=np.meshgrid(np.arange(3.8,30,.06),np.arange(2.6,18.2,.06));d=path_sd(ex,ez)
edge=np.argwhere((d>.06)&(d<.22));put=[];nt=ns=0
for q,r in edge[rng.permutation(len(edge))]:
    x,z=ex[q,r],ez[q,r]
    if any(np.hypot(x-a,z-b)<.62 for a,b in put): continue
    put.append((x,z))
    if rng.random()<.72:
        place('DR_Grass_e%03d'%nt,variants[rng.integers(len(variants))],x,H(x,z),z,rng.uniform(.55,.8));nt+=1
    else:
        m,size=rock_v[rng.integers(len(rock_v))]
        place('DR_Pebble_e%03d'%ns,m,x,H(x,z)-.02,z,rng.uniform(.14,.26)/max(size,.01));ns+=1
print('edge tufts',nt,'stones',ns,[round(v,2) for _,v in rock_v])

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
