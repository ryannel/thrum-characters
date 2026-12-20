"""Screen proposed camera positions before requesting any auxiliary maps."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .rig import VIEWS
from clay.project import correspondences
from clay.rig import template
from clay.anchors import coordinates,frontal


def angles(rotation):
    # A camera moves to +X when the model would turn towards image left.
    # Roll about the optical axis is applied last.
    roll,elevation,yaw=rotation.as_euler('ZXY',degrees=True)
    return np.array([-yaw,elevation,roll])


def projective_pose(reference,observed):
    """Fit 2-D anchors to a fixed template with an unrestricted weak-perspective
    camera. No requested angle, sheet index or normal/depth map enters here."""
    obj=reference-reference.mean(0)
    image=observed*[1.,-1.]
    image-=image.mean(0)
    B=np.linalg.lstsq(obj,image,rcond=None)[0].T
    u,s,vt=np.linalg.svd(B,full_matrices=False)
    a,b=u@vt
    seed=Rotation.from_matrix(np.stack([a,b,np.cross(a,b)]))
    scale=s.mean()
    def residual(q):
        p=Rotation.from_rotvec(q[:3]).apply(obj)[:,:2]
        return (np.exp(q[3])*p+q[4:]-image).ravel()/scale
    fit=least_squares(residual,np.r_[seed.as_rotvec(),np.log(scale),0.,0.],
                      loss='soft_l1',f_scale=2.,max_nfev=100)
    err=np.linalg.norm(residual(fit.x).reshape(-1,2),axis=1)
    return Rotation.from_rotvec(fit.x[:3]),float(np.median(err))


def circular_error(value,desired):
    return (np.asarray(value)-desired+180.)%360.-180.


def pose_sensitivity(reference,observed,rotation):
    """Local angular response to isotropic landmark jitter. Use the per-coordinate
    residual RMS after fitting rotation, magnification and translation. Centring
    removes translation. Keep scale in the Jacobian to account for foreshortening."""
    p=rotation.apply(reference-reference.mean(0))
    xy=p[:,:2]
    target=(observed-observed.mean(0))*[1.,-1.]
    scale=(xy*target).sum()/max((xy*xy).sum(),np.finfo(float).eps)
    if scale<=0:
        return None
    d=np.cross(np.eye(3)[:,None,:],p)[:,:,:2].reshape(3,-1).T
    jac=np.column_stack([d,xy.ravel()])
    dof=xy.size-6
    if dof<=0 or np.linalg.matrix_rank(jac)<4:
        return None
    jitter=np.linalg.norm(target/scale-xy)/np.sqrt(dof)
    return np.linalg.pinv(jac)[:3]*jitter


def angular_radius(rotation,sensitivity,front=None):
    """First-order sensitivity, in degrees. A diagnostic, not a confidence
    interval. Propagate separate observation noise in both frames in quadrature.
    Shared biases from landmarks, lens or template mismatch can exceed this."""
    if sensitivity is None or (front is not None and front[1] is None):
        return np.full(3,180.)
    relative=rotation if front is None else rotation*front[0].inv()
    def propagate(derivative,response):
        eps=1.e-6
        columns=[]
        for axis in np.eye(3):
            step=Rotation.from_rotvec(axis*eps)
            delta=circular_error(angles(derivative(step)),angles(derivative(step.inv())))
            columns.append(delta/(2*eps))
        return np.linalg.norm(np.column_stack(columns)@response,axis=1)
    radius=propagate(lambda d:d*relative,sensitivity)
    if front is not None:
        radius=np.hypot(radius,propagate(lambda d:relative*d.inv(),front[1]))
    return np.minimum(radius,180.)


@dataclass
class Observation:
    landmarks:np.ndarray
    pose:Rotation


def detect(crops):
    import mediapipe as mp
    from landmarks import detector_model
    cfg=mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(detector_model())),
        num_faces=1,output_facial_transformation_matrixes=True)
    observations=[]
    with mp.tasks.vision.FaceLandmarker.create_from_options(cfg) as detector:
        for rgb in crops:
            scale=800/len(rgb)
            frame=cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            img=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(frame))
            r=detector.detect(img)
            if not r.facial_transformation_matrixes:
                observations.append(None)
                continue
            pts=np.array([(p.x*rgb.shape[1],p.y*rgb.shape[0]) for p in r.face_landmarks[0]])
            observations.append(Observation(pts,Rotation.from_matrix(r.facial_transformation_matrixes[0][:3,:3])))
    return observations


def evaluate(obs,recipe,top):
    if len(obs)!=len(VIEWS):
        raise ValueError('Expected ten observations')
    base=obs[0]
    if base is None:
        raise ValueError('No front scan landmarks')
    span=recipe['pupilSpanMm']
    p,center,px=coordinates(base.landmarks,span)
    head=frontal(template(recipe),p,(center[1]-top)/px,span)
    def fitted(row):
        obj,xy=correspondences(head,row.landmarks)
        camera,error=projective_pose(obj,xy)
        return camera,error,pose_sensitivity(obj,xy,camera)
    ref,_,front_response=fitted(base)
    output=[]
    for view,row in zip(VIEWS,obs):
        entry=dict(name=view.name,targetDeg=[view.azimuth,view.elevation,0])
        output.append(entry)
        if row is None:
            continue
        camera,error,response=fitted(row)
        entry['reprojectionMedianMm']=error
        anchor=None if view.name=='front' else (ref,front_response)
        entry['sensitivityDeg']=angular_radius(camera,response,anchor).round(3).tolist()
        entry['detectorAbsoluteDeg']=angles(row.pose).round(2).tolist()
        entry['templateAbsoluteDeg']=angles(camera).round(2).tolist()
        entry['detectorRelativeDeg']=angles(row.pose*base.pose.inv()).round(2).tolist()
        entry['templateRelativeDeg']=angles(camera*ref.inv()).round(2).tolist()
    return output


def prominences(rgb):
    """Signed orientation cue only. A tip projecting past the brow and
    lips is a stronger signal than a smooth back-of-skull outline."""
    m=rgb.min(2)<215
    y,x=np.where(m)
    if not len(x) or np.ptp(x)<2 or np.ptp(y)<20:
        return None
    h=np.ptp(y)
    rows=np.arange(y.min()+round(.38*h),y.min()+round(.67*h))
    radius=round(.096*h)
    def peak(field):
        edge=-field.argmax(1)
        above,below=edge[rows-radius],edge[rows+radius]
        return float(np.max(edge[rows]-np.maximum(above,below))/np.ptp(x))
    return [peak(m),peak(m[:,::-1])]


def assess(rows,crops,review,tolerance=7.5):
    """No requested angle substitutes for a missing measurement. Separate
    strong evidence of an error from a direction requiring inspection."""
    if not 0<tolerance<90 or len(rows)!=len(VIEWS) or len(crops)!=len(VIEWS):
        raise ValueError('Invalid camera assessment')
    output=[]
    for i,(view,row,rgb,cell) in enumerate(zip(VIEWS,rows,crops,review['cells'],strict=True),1):
        if cell['index']!=i or row['name']!=view.name:
            raise ValueError('Wrong tile order')
        flags=[]
        inspect=[]
        if cell['heads']!=1:
            flags.append('head count')
        if cell['light']['flags']:
            flags.append('lighting')
        if cell['clipped']:
            # A clipped neck base does not imply a missing crown.
            m=rgb.min(2)<215
            if m[0].any() or m[:,0].any() or m[:,-1].any():
                flags.append('side or crown clipped')
            else:
                inspect.append('lower edge touches crop')
        entry=dict(row,index=i,flags=flags,inspect=inspect)
        output.append(entry)
        if view.name in ('front','left45','right45','above','below'):
            if 'detectorRelativeDeg' not in row:
                inspect.append('missing face pose')
                continue
            key='AbsoluteDeg' if i==1 else 'RelativeDeg'
            estimates=np.array([row[k+key] for k in ('detector','template')])
            if not np.all(np.isfinite(estimates)):
                inspect.append('invalid face pose')
                continue
            delta=circular_error(estimates,entry['targetDeg'])
            entry['errorDeg']=delta.round(2).tolist()
            radius=np.asarray(row.get('sensitivityDeg',[180.]*3))
            if radius.shape!=(3,) or not np.isfinite(radius).all() or (radius<0).any():
                inspect.append('invalid pose sensitivity')
                continue
            for idx,axis in enumerate(('azimuth','elevation','roll')):
                d=delta[:,idx]
                same_side=(d>tolerance).all() or (d<-tolerance).all()
                if same_side and abs(d[1])-radius[idx]>tolerance:
                    flags.append(axis+' outside tolerance')
                elif abs(d[1])+radius[idx]>tolerance or abs(d[0])>tolerance or abs(d[0]-d[1])>tolerance:
                    inspect.append(axis+' uncertain')
        else:
            if 'detectorRelativeDeg' in row:
                inspect.append('unexpected face detection')
            peaks=prominences(rgb)
            entry['prominence']=peaks
            if peaks and view.name in ('left','right'):
                actual=int(np.argmax(peaks))
                if actual!=int(view.name=='right') and abs(peaks[0]-peaks[1])>.03:
                    flags.append('opposite profile direction')
            inspect.append('no reliable numerical pose for this view')
    blocked=[r['index'] for r in output if r['flags']]
    pending=[r['index'] for r in output if r['inspect']]
    return dict(toleranceDeg=tolerance,cells=output,blocked=blocked,inspect=pending,
                status='blocked' if blocked else ('inspect' if pending else 'checked'))
