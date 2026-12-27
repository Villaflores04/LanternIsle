"""Makes models/village.glb smaller without changing how it looks: drops nodes the game removes on load, texture
coordinates on untextured parts and duplicate vertices, and stores positions as 16-bit (KHR_mesh_quantization).
Usage: python3 tools/optimize_village.py in.glb out.glb"""
import json,struct,sys,re
import numpy as np
d=open(sys.argv[1],'rb').read();n=struct.unpack('<I',d[12:16])[0];j=json.loads(d[20:20+n]);B=d[28+n:]
DT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32};NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}
def raw(v):v=j['bufferViews'][v];o=v.get('byteOffset',0);return B[o:o+v['byteLength']]
def read(i):
    a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];t=np.dtype(DT[a['componentType']]);c=NC[a['type']]
    st=v.get('byteStride',c*t.itemsize);b=np.frombuffer(raw(a['bufferView']),np.uint8)[a.get('byteOffset',0):]
    return np.stack([b[k*st:k*st+c*t.itemsize] for k in range(a['count'])]).view(t).reshape(a['count'],c)
# nodes the game throws away on load (it has its own sea and boats)
nodes=j['nodes'];dead=set()
def kill(i):
    dead.add(i);[kill(c) for c in nodes[i].get('children',[])]
for r in j['scenes'][0]['nodes']:
    if re.match('(Sea|Shallows|Foam|Wash|Boat)',nodes[r].get('name','')):kill(r)
keep=[i for i in range(len(nodes)) if i not in dead];new={o:k for k,o in enumerate(keep)}
anim=j.pop('animations',[])  # only the discarded sea foam is animated
assert not j.get('skins') and all(c['target'].get('node') in dead for a in anim for c in a['channels'])
views=[];accs=[]
def view(data,target=None,stride=None):
    v={'buffer':0,'data':data}
    if target:v['target']=target
    if stride:v['byteStride']=stride
    views.append(v);return len(views)-1
def accessor(arr,ct,typ,stride=None,**extra):
    data=arr.tobytes();accs.append(dict(bufferView=view(data,34963 if typ=='SCALAR' else 34962,stride),componentType=ct,count=len(arr),type=typ,**extra));return len(accs)-1
def pad4(a):  # vertex attributes must sit on 4-byte boundaries
    w=a.shape[1]*a.dtype.itemsize;extra=(-w)%4//a.dtype.itemsize
    return (np.pad(a,((0,0),(0,extra))),w+extra*a.dtype.itemsize) if extra else (a,w)
def textured(m):
    s=json.dumps(j['materials'][m]) if m is not None else '';return 'Texture' in s
meshes=[];xform=[];mmap={}
for mi in sorted({nodes[i]['mesh'] for i in keep if 'mesh' in nodes[i]}):
    prims=j['meshes'][mi]['primitives'];P=[read(p['attributes']['POSITION']) for p in prims]
    lo=np.min([p.min(0) for p in P],0).astype(float);hi=np.max([p.max(0) for p in P],0).astype(float)
    c=(lo+hi)/2;s=max((hi-lo).max()/2/32767,1e-9);out=[]
    for p,pos in zip(prims,P):
        assert not p.get('targets') and set(p['attributes'])<={'POSITION','NORMAL','TEXCOORD_0'},p['attributes']
        q=np.round((pos-c)/s).astype(np.int16)
        att={k:read(a) for k,a in p['attributes'].items() if k!='POSITION' and (k!='TEXCOORD_0' or textured(p.get('material')))}
        parts=[q]+list(att.values())
        key=np.concatenate([np.ascontiguousarray(x).view(np.uint8).reshape(len(q),-1) for x in parts],1)
        _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
        order=np.argsort(first);rank=np.empty_like(order);rank[order]=np.arange(len(order));first=first[order];inv=rank[inv.ravel()]
        idx=read(p['indices']).ravel() if 'indices' in p else np.arange(len(q));idx=inv[idx]
        a,st=pad4(q[first]);A={'POSITION':accessor(a,5122,'VEC3',st,min=q[first].min(0).tolist(),max=q[first].max(0).tolist())}
        for k,x in att.items():
            old=j['accessors'][p['attributes'][k]];a,st=pad4(x[first])
            A[k]=accessor(a,old['componentType'],old['type'],st,**({'normalized':True} if old.get('normalized') else {}))
        big=len(first)>65535
        np_=dict(p,attributes=A,indices=accessor(idx.astype(np.uint32 if big else np.uint16),5125 if big else 5123,'SCALAR'));out.append(np_)
    mmap[mi]=len(meshes);meshes.append(dict(j['meshes'][mi],primitives=out));xform.append((c.tolist(),s))
# each mesh hangs on a child node that scales the 16-bit positions back to size; the named node stays as it was
out_nodes=[];extra=[]
for i in keep:
    nd=dict(nodes[i]);ch=[new[c] for c in nd.pop('children',[]) if c in new]
    if 'mesh' in nd:
        k=mmap[nd.pop('mesh')];c,s=xform[k];ch.append(len(keep)+len(extra));extra.append({'name':nd.get('name','')+'_q','mesh':k,'translation':c,'scale':[s,s,s]})
    if ch:nd['children']=ch
    out_nodes.append(nd)
for im in j.get('images',[]):im['bufferView']=view(raw(im['bufferView']))
j['nodes']=out_nodes+extra;j['meshes']=meshes;j['accessors']=accs
j['scenes'][0]['nodes']=[new[r] for r in j['scenes'][0]['nodes'] if r in new]
buf=bytearray()
for v in views:
    data=v.pop('data')
    while len(buf)%4:buf.append(0)
    v['byteOffset']=len(buf);v['byteLength']=len(data);buf+=data
while len(buf)%4:buf.append(0)
j['bufferViews']=views;j['buffers']=[{'byteLength':len(buf)}]
for k in('extensionsUsed','extensionsRequired'):j[k]=sorted(set(j.get(k,[]))|{'KHR_mesh_quantization'})
js=json.dumps(j,separators=(',',':')).encode();js+=b' '*(-len(js)%4)
open(sys.argv[2],'wb').write(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
