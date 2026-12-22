"""Bind the head stamp and offset controls to one verified covered body capture.

Everything in this module is offline. The caller passes only training arrays.
Wider validation windows never enter the fitting interface.
"""
from dataclasses import replace
from functools import cached_property

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

import h3_capture_front as source
import h3_front_transfer as transfer
from h3_front_resolution import resize, register
from h3_front_observe import calibrate, interior, unit
from h3_phase_audit import combine, slope_statistics
from h3_local import sample, check
from h3_review_detail import REGIONS
from h3_refine import split
from h3 import SIZE
from depth.integration.screened import integrate
from sculpt.sequence import complete
from sculpt.surface import Surface

METHODS = {
    "four": ("Four offsets", "Use four depth predictions of the same pixels. Keep the supplied whole-frame normals and original grid."),
    "dense": ("Denser frame", "Use 1,536-row whole-frame directions on a finer grid at the head and both hands."),
    "locally": ("Local directions", "Same finer grid. Use registered face and hand directions where they agree with the whole figure."),
    "confirm": ("Supported turns", "Keep fine face relief at turns also seen in the denser full frame. Keep the hand measurements unchanged."),
}


def training_arrays(data, plan):
    required = {f"pointmap{i}" for i in range(4)} | {"normal1024","normal1536"}
    for part in transfer.PARTS:
        suffix = REGIONS[part][0]
        required.update({task+suffix for task in ("normal","pointmap")})
    if not required.issubset(plan["jobs"]) or not required.issubset(data):
        raise ValueError("Missing range passes or directions")
    return {k:data[k] for k in sorted(required)}


def range_audit(data, standard):
    """Measure registered slopes before any integration, including the other diagonals."""
    n = data["normal1024"]
    mask = resize(interior(standard.valid,8),n.shape[:2])
    scale = standard.camera.scale*len(n)/len(standard.z)
    ref = resize(standard.normal,mask.shape)
    records = {}
    for count in (1,2,4):
        joined = combine([data["pointmap"+str(i)] for i in (0,2,1,3)[:count]])
        z = joined[:,:,2]
        (k,b),diff = register(z,standard)
        observed = slope_statistics(z.astype(float)*k+b,n,scale,mask,original_n=ref)
        observed.update(fit=[round(float(t),9) for t in (k,b)],held=diff)
        records[str(count)] = observed
    return records


def crop_pair(folder, arrays, window, suffix):
    """Match the two raw sensor grids at centres from the one immutable colour frame."""
    box = window["normal"+suffix]["box"]
    if box!=window["pointmap"+suffix]["box"]:
        raise ValueError("Different colour sensor windows")
    local = unit(arrays["normal"+suffix]),arrays["pointmap"+suffix][:,:,2]
    shape = local[1].shape
    with np.load(folder/"fields.npz",allow_pickle=False) as main:
        n = unit(main["normal"])
        z = main["pointmap"][:,:,2]
    whole = unit(sample(n,box,shape,SIZE)),sample(z,box,shape,SIZE)
    with Image.open(folder/"image.png") as original:
        if original.size!=SIZE:
            raise ValueError("Different camera grid")
        rgb = original.crop(box).convert("RGB")
    stats,m1,m2,outline = check(whole,local,np.asarray(rgb.resize(shape[::-1],Image.Resampling.LANCZOS)))
    mask = cv2.erode((m1&m2&outline).astype("uint8"),np.ones((9,9),np.uint8)).astype(bool)
    if int(mask.sum())!=stats["common"]:
        raise ValueError("Changed validity area")
    return box,whole,local,mask,stats,m1&outline,m2&outline


class OneFrame:
    def __init__(self, spec, plan, training):
        if set(training)!=set(training_arrays(training,plan)):
            raise ValueError("Do not pass validation predictions to the fitter")
        self.folder = source.RAW/spec["job"]
        self.spec = spec
        self.window = {k:plan["jobs"][k] for k in training}
        self.data = training
        self.standard = source.read_front(spec,1).view
        self.fields = {}

    @cached_property
    def average(self):
        depth = combine([self.data["pointmap"+str(i)] for i in (0,2,1,3)])[:,:,2]
        fit,_ = register(depth,self.standard)
        return depth,fit

    def turn(self, part):
        if part not in self.fields:
            suffix = REGIONS[part][0]
            box,whole,local,mask,*_ = crop_pair(self.folder,self.data,self.window,suffix)
            matrix,stats = calibrate(whole[0],local[0],mask)
            self.fields[part] = ((local[0]@matrix.T).astype("f"),stats["rotvecDeg"],box)
        return self.fields[part]

    def range_fit(self, view):
        depth,(scale,bias) = self.average
        z = (resize(depth,view.z.shape).astype(float)*scale+bias).astype("f")
        if not np.isfinite(z[view.valid]).all():
            raise ValueError("Invalid measured depth")
        values,n = complete(replace(view,z=z))
        return transfer.body(view,values,n)

    def displacement(self, view, z, part, method, box, grid):
        """Use the archived head-grid control verbatim for the full-frame alternative."""
        dense = self.data["normal1536"]
        if method=="dense":
            return transfer.patch(view,z,part,"frame",box,grid,dense)
        local,rotation,paired_box = self.turn(part)
        if box!=paired_box or local.shape!=(1024,768,3):
            raise ValueError("Unregistered local normals")
        a,b,c,d = box
        x0,x1,y0,y1 = grid
        y,x = np.mgrid[y0:y1+1,x0:x1+1].astype("f")*.5
        h,w = view.z.shape
        u = ((x+.5)*(SIZE[0]/w)-a)*(768/(c-a))-.5
        j = ((y+.5)*(SIZE[1]/h)-b)*(1024/(d-b))-.5
        dist = np.minimum.reduce((u,j,767-u,1023-j))
        valid = transfer.sample(view.valid,x,y)>.999
        before = transfer.sample(z,x,y)
        base = unit(transfer.sample(view.normal,x,y))
        fade = valid*np.clip(dist/(768*.14),0.,1.)
        local_n = transfer.fuse(base,unit(transfer.sample(local,u,j)),fade)
        use = np.ones_like(dist)
        if method=="confirm" and part=="head":
            full = unit(transfer.sample(dense,(x+.5)*(dense.shape[1]/w)-.5,
                                        (y+.5)*(dense.shape[0]/h)-.5))
            use = transfer.turn_support(full)
            n = transfer.fuse(base,full,fade)
            local_n = unit(n+use[:,:,None]*(local_n-n))
        after = integrate(before,local_n,valid,view.camera.scale*2,.012,step=.060)
        reach = ndimage.distance_transform_edt(valid)
        edge = np.clip((reach-4)/9,0.,1.)*np.clip((dist-6)/(768*.12),0.,1.)
        edge = edge*edge*(3-2*edge)
        delta = edge*.003*np.tanh((after-before)/.003)
        record = dict(grid=list(grid),valid=int(valid.sum()),rotation=rotation,
                      accepted=int((valid&(use>.5)).sum()),
                      shiftMm=np.percentile(np.abs(delta[valid])*1000,[50,95,100]).round(5).tolist())
        return delta,edge,record

    def refine(self,view,mesh,z,method):
        count = int(view.foreground.sum())
        boxes = {part:self.window["normal"+REGIONS[part][0]]["box"] for part in transfer.PARTS}
        regions = {k:transfer.extent(box,view.z.shape) for k,box in boxes.items()}
        active = np.zeros(len(mesh.xyz),bool)
        near = ndimage.distance_transform_edt(view.valid)[view.foreground]
        y,x = np.where(view.foreground)
        for a,b,c,d in regions.values():
            active[:count] |= (x*2>a)&(x*2<b)&(y*2>c)&(y*2<d)&(near>2.)
        xyz,faces = split(mesh.xyz,mesh.faces,active)
        xy = view.camera.project(xyz)[:,:2]*2.
        if np.max(np.abs(xy-np.rint(xy)))>.001:
            raise ValueError("Check half-pixel spacing")
        x,y = np.rint(xy).astype(int).T
        dz,taken = np.zeros((2,len(x)))
        details = {}
        for part,grid in regions.items():
            a,b,c,d = grid
            delta,weight,details[part] = self.displacement(view,z,part,method,boxes[part],grid)
            idx = np.flatnonzero((x>=a)&(x<=b)&(y>=c)&(y<=d))
            at = (y[idx]-c,x[idx]-a)
            selected = weight[at]>taken[idx]
            dz[idx[selected]] = delta[at][selected]
            taken[idx[selected]] = weight[at][selected]
        xyz[:,2] += dz
        refined = Surface(xyz.astype("f").astype(float),faces,np.zeros(len(xyz),"f"))
        target = z.copy()
        target[view.foreground] = refined.xyz[:count,2]
        return refined,target,details

    def solve(self,photo,method):
        if method not in METHODS or photo.meta["job"]!=self.spec["job"]:
            raise ValueError("Different front or invalid method")
        if not hasattr(self,"initial"):
            self.initial = self.range_fit(photo.view)
        model,support,z,detail = source.stamp(photo,self.initial,dict(used="whole",method=method))
        if method!="four":
            model,z,details = self.refine(photo.view,model,z,method)
            support = np.pad(support,(0,len(model.xyz)-len(support)))
            detail.update(windows=details)
        return model,support,z,detail
