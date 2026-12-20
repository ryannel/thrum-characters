"""Fit the ten-view sheets as independent, uncertain observations of one HM08 head."""
import json, sys
from pathlib import Path
import cv2
import numpy as np
from scipy import sparse
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'67-direct'))
from build import Still, render
from capture import prepare, ROOT, sha
from head import solve, foreground, filled, cross, neighbor, normals, camera, unit, ramp
from raster import read, raster, sample, interp, save
from capture_light import landmarks
from multifit import depth_scale, depth_axis, signed, angular
from locks import groom
from atlas_profiles import profiles
from ear_check import register

# Initial poses in sheet order. Refine separately because the generated cameras
# are approximate, especially the rear obliques and the tilted views.
POSES = [(i,0) for i in (0,-45,-90,-135,180,135,90,45)] + [(0,15),(0,-20)]
REDUCE = 4

def rotation(yaw,pitch):
    a,b = np.deg2rad([yaw,pitch])
    c,s = np.cos(a),np.sin(a)
    h,k = np.cos(b),np.sin(b)
    return np.array([[c,0,s],[s*k,h,-k*c],[-s*h,k,c*h]])

def project(v,cam):
    x,y,a,b,yaw,pitch = cam
    return ((v+[0,0,75])@rotation(yaw,pitch).T)*[a,-b,1]+[x,y,0]

def calibrate(v,t,mask,angles):
    y,x = np.where(mask)
    top = y.min()
    bottom = y.max()
    limit = top+(bottom-top)*.77
    upper = x[y<limit]
    yaw,pitch = angles
    initial = (v+[0,0,75])@rotation(yaw,pitch).T
    mid = initial[initial[:,1]>-70,0]
    scale = np.ptp(upper)/np.ptp(mid)
    start = np.array([.5*(upper.min()+upper.max()-scale*(mid.max()+mid.min())),
                      top+scale*initial[:,1].max(),scale,scale,yaw,pitch])
    prior = np.array([30,30,.19*scale,.19*scale,6,2.5])
    cfg = start.copy()
    sdf = signed(mask.astype('uint8'))
    h,w = mask.shape
    for _ in range(4):
        pos = project(v,cfg)
        hit,bar,_ = raster(pos,t,w,h)
        m = (hit>=0).astype('uint8')
        j,i = np.where((m-cv2.erode(m,None))>0)
        use = (j<limit)&(i>0)&(i<w-1)&(j>0)
        j,i = j[use][::3],i[use][::3]
        contour = interp(v,t,hit[j,i],bar[j,i])
        def objective(params):
            xy = project(contour,params)[:,:2]
            residual = map_coordinates(sdf,xy.T[::-1],order=1,mode='nearest',output=float)
            return np.r_[residual-1,24*(params-start)/prior,
                         90*(params[2]-params[3])/scale]
        cfg = least_squares(objective,cfg,loss='soft_l1',f_scale=6,max_nfev=18,
                            bounds=(start-1.6*prior,start+1.6*prior)).x
    return cfg

def anchor(v,fit,photo):
    # Retain the identity of the approved front, including changes in feature
    # height relative to the single-view initializer.
    marks = np.asarray(landmarks(photo))
    if len(marks)<478:
        raise ValueError('Missing frontal landmarks')
    center,px = camera(marks,fit.cfg.get('pupilSpanMm',62.5))
    ids = [468,473,33,133,362,263,1,2,168,98,327,61,291,13,17,152,234,454,10]
    dst = (marks[ids]-center)/[px,-px]
    src = (fit.pts[ids]-fit.center)/[fit.scale/100,-fit.scale/100]
    delta = RBFInterpolator(src,dst-src,smoothing=160)(v[:,:2])
    v = v.copy()
    v[:,:2] += np.clip(delta,-6,6)*(ramp(-70,-18,v[:,2])*ramp(-125,-95,v[:,1]))[:,None]
    return v, np.r_[center/REDUCE,px/REDUCE,px/REDUCE,0.,0.]

def largest(mask):
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    return labels==1+stats[1:,4].argmax()

def align(field,mask,reference):
    # Map the reference crop to this field, allowing independent offsets and
    # scales. A global resize alone cannot fix shifts between adjacent heads.
    def bounds(m):
        y,x = np.where(m)
        return np.float32([x.min(),y.min(),np.ptp(x),np.ptp(y)])
    a,b = bounds(reference),bounds(mask)
    ratio = b[2:]/a[2:]
    M = np.c_[np.diag(ratio),b[:2]-a[:2]*ratio]
    def warp(img):
        return cv2.warpAffine(img,M,reference.shape[::-1],flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
    def iou(m):
        return float((reference&m).sum()/(reference|m).sum())
    raw = iou(mask)
    moved = warp(mask.astype('uint8'))>0
    if iou(moved)<=raw:
        return field, mask, [raw,raw]
    return warp(field),moved,[raw,iou(moved)]

def load(name,out,d):
    src = HERE.parent/'68-ten-view/flat'/name
    sheet = src/'sheet.jpg'
    digest = sha(sheet)
    meta = json.loads(sheet.with_suffix('.json').read_text())
    review = json.loads((src/'review.json').read_text())
    if (meta['inputs']!={'front.png':sha(d/'front.png')} or meta['sha256']!=digest or
            review['sha256']!=digest or len(review['cells'])!=len(POSES)):
        raise ValueError('Stale or mismatched sheet')
    photos = [read(sheet)]
    hashes = {'colour':digest}
    for kind in ('depth','normal'):
        path = out/(kind+'.png')
        receipt = json.loads(path.with_suffix('.json').read_text())
        hashes[kind] = sha(path)
        if receipt['inputs']!={sheet.name:digest} or receipt['sha256']!=hashes[kind]:
            raise ValueError('Stale '+kind)
        photos.append(read(path))
    if any(im.shape[:2]!=tuple(review['size'][::-1]) for im in photos):
        raise ValueError('Mismatched dimensions')
    views = []
    textures = {}
    for i,cell in enumerate(review['cells']):
        if cell['index']!=i+1 or cell['heads']!=1 or cell['boxes'][0][1]<=0 or cell['light']['flags']:
            raise ValueError('Bad source cell',i+1)
        l,u,r,b = cell['crop']
        crop = [im[u:b,l:r] for im in photos]
        if i in (0,2,4,6):
            textures[i] = crop[0].copy()
        rgb,depth,normal = [cv2.resize(im,None,fx=1/REDUCE,fy=1/REDUCE,interpolation=cv2.INTER_AREA) for im in crop]
        ref = foreground(rgb)
        depth,dm,di = align(depth,largest(depth.min(2)<224),ref)
        normal,nm,ni = align(normal,largest(normal.max(2)>55),ref)
        safe = cv2.erode((ref&dm&nm).astype('uint8'),np.ones((11,11),'uint8'))
        if min(di[1],ni[1])<.9:
            raise ValueError('Poorly registered field',i+1,di,ni)
        stats = dict(index=i+1,depthIoU=di,normalIoU=ni)
        views.append((rgb,ref,safe,depth,normal,stats))
    return views,textures,hashes

def dot(a,b):
    return np.einsum('ij,ij->i',a,b)

def refine(v,t,views,front,out,report):
    v,profile_cams = profiles(v,t,views,project,report)
    v = register(v,t,views,profile_cams,project,report)
    print(report["earRegistration"],flush=True)
    W = neighbor(len(v),t)
    L = sparse.eye(len(v))-W
    normals0 = normals(v,t)
    direction = unit(W@(W@(W@normals0)))
    # Protect fine folds and taper out at the portrait cut.
    direction *= (ramp(-132,-85,v[:,1])*ramp(.3,.96,dot(direction,normals0)))[:,None]
    i,j = sparse.triu(W,1).nonzero()
    length = np.linalg.norm(v[i]-v[j],axis=1)
    D = sparse.csr_matrix((np.tile([1.,-1.],len(i)),np.c_[i,j].ravel(),
                           np.arange(0,2*len(i)+1,2)),shape=(len(i),len(v)))
    prior = .23*sparse.eye(len(v))+6*L.T@L+.65*D.T@D
    da = np.zeros(len(v))
    db = np.zeros(len(v))
    na = sparse.csr_matrix(prior.shape)
    nb = np.zeros(len(v))
    panels, cams, records = [],[],[]
    for k,(rgb,ref,safe,depth,normal,info) in enumerate(views):
        cam = profile_cams[k] if k in profile_cams else (calibrate(v,t,ref,POSES[k]) if k else front)
        cams.append(cam)
        R = rotation(*cam[4:])
        p = project(v,cam)
        xy = p[:,:2]
        hit,_,z = raster(p,t,*ref.shape[::-1])

        view = normals0@R.T
        visible = ((view[:,2]>.37)&(v[:,1]>-112)&(sample(safe,xy)>0)&
                   (p[:,2] >= sample(z,xy)-1.6)&(xy.min(1)>0)&(xy[:,0]<ref.shape[1])&(xy[:,1]<ref.shape[0]))
        if visible.sum()<100:
            raise ValueError('Insufficient visibility',k)
        raw = sample(depth_axis(depth),xy)
        a,b,confidence = depth_scale(raw[visible],p[visible,2])
        err = raw*a+b-p[:,2]
        field = unit(sample(cv2.GaussianBlur(normal.astype('f')/127.5-1,(0,0),1),xy)*[-1,1,1])
        def score(s):
            return np.median(dot(field[visible]*s,view[visible]))
        signs = [(1,1,1),(-1,1,1),(1,-1,1),(-1,-1,1)]
        sign = max(signs,key=score)
        if score(sign)<score(signs[0])+.024:
            sign = signs[0]
        field *= sign
        angle = angular(field,view)
        quality = visible*ramp(.36,.86,view[:,2])*ramp(65,20,angle)
        c = direction@R[2]
        # Robust relief term and observed tangent-plane constraints per mesh edge.
        wd = quality*confidence/(1+(err/6)**2)
        da += wd*c*c
        db += wd*c*np.clip(err,-4,4)
        n = unit(field[i]+field[j])@R
        target = dot(n,v[j]-v[i])
        wn = np.minimum(quality[i],quality[j])/(1+(target/np.maximum(length*.45,.1))**2)
        A = sparse.csr_matrix((np.c_[dot(n,direction[i]),-dot(n,direction[j])].ravel(),
                               D.indices,D.indptr),shape=D.shape)
        na += A.T@sparse.diags(wn)@A
        nb += A.T@(wn*target)
        info.update(camera=cam.tolist(),visible=int(visible.sum()),depthConfidence=confidence,
                    depthMedianResidualMm=float(np.median(abs(err[visible]))),depthWeight=float(wd.sum()),
                    normalSign=sign,normalMedianDeg=float(np.median(angle[visible])),normalWeight=float(wn.sum()))
        print(k+1, 'IoU / depth confidence / normal error', *(round(float(q),3) for q in
              [info['depthIoU'][1],info['normalIoU'][1],confidence,info['normalMedianDeg']]),flush=True)
        records.append(info)

    report['views'] = records
    def move(d,n):
        shift = spsolve(prior+d*sparse.diags(da)+n*na,d*db+n*nb)
        delta = direction*(W@(W@(3*np.tanh(shift/3))))[:,None]
        for _ in range(3):
            delta = .4*delta+.6*(W@delta)
        return delta
    full = move(1,2)
    base = cross(v,t)
    for scale in (1.,.75,.5,.25,.125):
        result = v+full*scale
        ratio = dot(base,cross(result,t))/np.maximum(dot(base,base),1e-16)
        if ratio.min()>.36:
            break
    else:
        raise ValueError('Fold in multi-view solve')
    def rms(delta):
        return float(np.sqrt(np.mean(dot(delta,delta)))*scale)
    report['fit'] = dict(scale=scale,minOrientedAreaRatio=float(ratio.min()),rmsMm=rms(full),
                         withoutNormalsDeltaMm=rms(full-move(1,0)),withoutDepthDeltaMm=rms(full-move(0,2)))
    if min(report['fit']['withoutNormalsDeltaMm'],report['fit']['withoutDepthDeltaMm'])<.001:
        raise ValueError('One or more inactive fields')
    for (rgb,*_),cam in zip(views,cams):
        hit,_,_ = raster(project(result,cam),t,*rgb.shape[1::-1])
        edge = cv2.morphologyEx((hit>=0).astype('uint8'),cv2.MORPH_GRADIENT,np.ones((4,4),'uint8'))
        rgb[edge>0] = [0,154,182]
        panels.append(cv2.resize(rgb,(264,280)))
    save(out/'registration.jpg',np.vstack([np.hstack(panels[:5]),np.hstack(panels[5:])]))
    return result,cams

def bake(v,t,uv,ti,cams,textures):
    """Use one colour source per anatomical feature. Blend only in broad skin regions."""
    h,w = 3072,1664
    q,b,_ = raster(np.c_[uv*[w,h],np.ones(len(uv))],ti,w,h)
    atlas = np.zeros((h,w,3),'uint8')
    vn = normals(v,t)
    images = {k:filled(im,foreground(im)) for k,im in textures.items()}

    def pixels(p,k):
        return (project(p,cams[k])[:,:2]+.5)*REDUCE-.5

    for start in range(0,h,100):
        tiles = q[start:start+100]
        ok = tiles>=0
        if not ok.any():
            continue
        p = interp(v,t,tiles[ok],b[start:start+100][ok])
        x,y,z = p.T
        front = sample(images[0],pixels(p,0)).astype('f')
        other = []
        for k in (2,4,6):
            xy = pixels(p,k)
            # Map the extended neck into available skin before reaching the crop.
            xy[:,1] -= ramp(-87,-155,y)*np.maximum(0,(pixels(v,k)[:,1].max()-.96*len(images[k])))
            view = sample(images[k],xy).astype('f')
            if k!=4:
                ear = ramp(58,74,abs(x))*ramp(-55,-80,z)*ramp(-130,-109,z)
                face_normal = unit(interp(vn,t,tiles[ok],b[start:start+100][ok]))
                soften = ear*ramp(.68,.18,abs(face_normal[:,0]))
                skin = sample(images[k],xy+[(1 if k==2 else -1)*26*cams[k][2]*REDUCE,0]).astype('f')
                view += .8*soften[:,None]*(skin-view)
            other.append(view)
        side = other[0]+ramp(-24,24,x)[:,None]*(other[2]-other[0])
        posterior = ramp(-104,-155,z)
        anterior = ramp(-46,-17,z)*(1-ramp(39,59,abs(x))*ramp(-6,-34,z))
        rgb = side*(1-posterior[:,None])+other[1]*posterior[:,None]
        atlas[start:start+100][ok] = front*anterior[:,None]+rgb*(1-anterior[:,None])
    valid = (q>=0).astype('uint8')
    for _ in range(10):
        atlas = np.where(valid[...,None]>0,atlas,cv2.dilate(atlas,None))
        valid = cv2.dilate(valid,None)
    mid = v[t].mean(axis=1)
    direct = (abs(mid[:,0])<50)&(mid[:,1]<30)&(mid[:,1]>-90)&(mid[:,2]>-25)
    ids,faces = np.unique(t[direct],return_inverse=True)
    close = (pixels(v[ids],0)+.5)/images[0].shape[1::-1]
    detail = (v[ids],faces.reshape(-1,3),vn[ids],close,images[0])
    pairs,idx = np.unique(np.c_[t[~direct].ravel(),ti[~direct].ravel()],axis=0,return_inverse=True)
    ii,jj = pairs.T
    return (v[ii],idx.reshape(-1,3),vn[ii],uv[jj],atlas),detail


def build(name):
    d = ROOT/'sources'/name
    out = HERE/name
    prepare(name)
    v,t,uv,ti,fit,initial = solve(d)
    views,textures,hashes = load(name,out,d)
    record = dict(preview=True,inputs=hashes,initializer=initial)
    v,front = anchor(v,fit,textures[0])
    v,cams = refine(v,t,views,front,out,record)
    print(record['fit'],flush=True)
    face,detail = bake(v,t,uv,ti,cams,textures)
    parts = {'Face':face,'Features':detail}
    parts.update(groom(d,v,t,fit,record))
    doc = Still()
    for part,arrays in parts.items():
        doc.append(part,arrays)
    doc.write(out/'head.glb')
    record.update(meshSha256=sha(out/'head.glb'),triangles={k:len(a[1]) for k,a in parts.items()})
    (out/'report.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    save(out/'study.jpg',np.hstack([render(parts.values(),a) for a in (0,-43,90,180)]))
    save(out/'shape.jpg',np.hstack([render([face,detail],a,clay=True) for a in (0,45,90)]))


if __name__ == '__main__':
    build(sys.argv[1])
