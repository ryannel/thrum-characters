"""Audit four open contacts on reloaded meshes. Record the actual target for each hit."""
import argparse

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

import h3_map_inputs as inputs
import h3_front_sections as cuts
from h3_seams_review import HERE,front,read,atomic,encode,PIN,fit,LABELS,diagonal
from h3_capture_checks import prepare
from h3_front_observe import angle
from depth.integration import hinges
from raster import raster

FILE = "seams-contacts.json"
PARENT = "bends"
KEYS = (PARENT,*LABELS)


def directions(plane,tight,wide,area,a,b,test,held):
    """Keep the original sampling positions fixed for every scoring method."""
    def measure(x,y,mask):
        gap = angle(x[mask],y[mask])
        if not len(gap) or not np.isfinite(gap).all():
            raise ValueError("Empty normal check")
        return dict(n=len(gap),large=int((gap>25.).sum()),
                    mean=round(float(np.average(gap,weights=area[mask])),4),
                    p95=round(float(np.percentile(gap,95)),4))
    turns = angle(plane[a],plane[b])
    return dict(raw=measure(plane,tight,test),wide=measure(plane,wide,test),
                held=measure(plane,wide,held),
                adjacent=dict(n=len(a),large=int((turns>25.).sum()),
                              p95=round(float(np.percentile(turns,95)),4)))


def separations(mesh,pairs,labels):
    gap = np.diff(mesh.xyz[pairs,2],axis=1).ravel()*1000.
    if not (gap>0.).all():
        raise ValueError("Inverted finger order")
    return [dict(count=int((labels==j).sum()),gapMm=np.percentile(gap[labels==j],[0,50,100]).round(5).tolist())
            for j in np.unique(labels)]


def layer(base,f,box,xy,cam,reach,opt,contact,rim,positions,field,planes):
    """Rasterise the input direction at photo centres, independent of the output GLB."""
    target,at,query,evidence,one = positions
    scale = np.subtract(box[2:],box[:2])/field.shape[:2][::-1]
    uv = (xy+.5)*scale-.5
    w,h = np.subtract(box[2:],box[:2]).tolist()
    hit = raster(np.c_[uv,base[:,2]],f,w,h)[0]
    free = (contact.query(base[:,:2])[0]<reach)&~rim
    free[contact.query(base[:,:2])[0]<.001] = True
    active = free[f].any(axis=1)
    # Recreate the transition the numerical solve actually reads. Use the same
    # camera equations as the fit so that vertex rounding cannot change a tilt.
    module = fit.separation
    coeff = module.projective.coefficients(base[:,:2],f,cam)[0]
    before = module.projective.normals(coeff,module.projective.coordinates(cam,base[:,2])[f])[0]
    if np.max(angle(before,planes))>.1:
        raise ValueError("Different incident planes")
    centre = base[f,:2].mean(1)
    ratio = module.turns.ramp(contact.query(centre)[0],opt.inner,opt.reach)
    desired = target+ratio[:,None]*(before-target)
    desired /= np.linalg.norm(desired,axis=1)[:,None]
    show = (hit>=0)&active[hit]
    flags = np.zeros_like(hit,dtype="uint8")
    style = np.select([~evidence,one,ratio>0.],[4,2,3],default=1)
    flags[show] = style[hit[show]]
    values = np.zeros((h,w,3))
    values[show] = desired[hit[show]]
    cache = cuts.Cache(cuts.HOME,False)
    row = inputs.layer(cache,cuts.Cache(cuts.BANK,False),box,values,flags,None)
    row["states"] = ["Outside this adjustment","From triangle centre","From the same side of the finger",
                     "Transition to the prior plane","Kept prior plane"]
    y,x = np.nonzero(show)
    columns = np.c_[at,query,ratio]
    row["readings"] = dict(cuts.tile(cache,(h,w),box,np.c_[x,y],np.rint(columns[hit[show]]*10000.).astype("i")),
                           block=cuts.BLOCK)
    inside = (flags==2)
    if not inside.any() or (one&~active).any():
        raise ValueError("Check visible contact readings")
    # Keep one reproducible spot where the input actually changed.
    mid = fit.bends.relief.unit(fit.bends.sample(field,at).astype(float))
    gap = angle(mid,desired)
    iy,ix = np.nonzero(inside)
    i = np.argmax(gap[hit[iy,ix]])
    best = [int(ix[i]+box[0]),int(iy[i]+box[1])]
    note = dict(queries=int(one.sum()),visible=int(inside.sum()),probe=best,
                angle=round(float(gap[hit[iy[i],ix[i]]]),5))
    return row,note


def measure(pin):
    if pin["choice"]!=fit.MAIN:
        raise ValueError("Check finger selection")
    study = diagonal.experiment()
    menu = cuts.read_build(cuts.BANK,pin["report"])["front"]
    v = study.trial.view
    cam = v.camera
    models,notes = {},{}
    for key in KEYS:
        row,mesh,flags = front.restore(menu["methods"][key])
        if row["glb"]!=pin["methods"][key]["mesh"]:
            raise ValueError("Different finger export")
        models[key] = mesh
        if key==PARENT:
            support = flags
        elif not np.array_equal(models[PARENT].faces,mesh.faces) or not np.array_equal(support,flags):
            raise ValueError("Different contact topology")
    parent = models[PARENT]
    chart = fit.registered(cam,parent.xyz,study.contact)
    rim = np.zeros(len(chart),bool)
    rim[fit.pinned.boundary(parent.faces,len(rim))] = True
    opt = fit.METHODS[fit.MAIN]
    solver = study.solver
    layers = {}
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        for name in fit.HANDS:
            field,_,box = study.fields[name]
            c = prepare(solver.folder,data,study.plan,name)
            ids,f,xy,pairs = fit.part(v,parent,chart,rim,field,box,fit.WINDOW)
            base = chart[ids]
            mid = chart[pairs,:2].mean(axis=1)
            tree = cKDTree(mid)
            i,j = tree.query_pairs(1.5,output_type="ndarray").T
            graph = sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(len(mid),len(mid)))
            n,group = sparse.csgraph.connected_components(graph,directed=False)
            if n!=2:
                raise ValueError("Check number of contact traces")
            positions = fit.targets(chart,parent.xyz[ids],cam,field,c.local_mask,ids,f,xy,pairs,fit.MAIN)
            at = positions[1]
            dist = tree.query(base[f,:2].mean(1))[0]
            eligible = ndimage.map_coordinates(ndimage.distance_transform_edt(c.local_mask),
                                               at.T[::-1],order=1,mode="constant")>=3
            valid = (dist<3.)&eligible
            held = valid&ndimage.map_coordinates(c.inner,at.T[::-1],order=0,mode="constant")
            close = (dist<1.)&eligible
            *_,i,j = hinges.pairs(f,len(ids))
            use = close[i]&close[j]
            tight,wide = (fit.bends.relief.unit(fit.bends.sample(a,at).astype(float)) for a in (field,c.adjusted))
            area = fit.separation.projective.coefficients(base[:,:2],f,cam)[1]
            distances = tree.query(base[:,:2])[0]
            selected = (ids<study.contact.sum())&(distances<14.)
            y,x = np.rint(base[selected,:2]).astype(int).T[::-1]
            use_field = v.valid[y,x]
            y,x = y[use_field],x[use_field]
            result = {}
            for key,mesh in models.items():
                points = mesh.xyz[ids]
                if key!=PARENT:
                    moved = np.any(points!=parent.xyz[ids],axis=1)
                    if (moved&(distances>=fit.METHODS[key].reach)).any():
                        raise ValueError("Surface moved beyond the selected contact radius")
                planes = fit.face_geometry(points,f)[0]@cam.R.T
                # Retain all incident faces. An isolated patch can miss the triangle
                # that wins a tie right at its fixed outer edge.
                hit = v.render(mesh.xyz,mesh.faces)[0][y,x]
                if (hit<0).any():
                    raise ValueError("A measured contact point was lost")
                original = parent.faces[hit]
                screen = fit.crop_camera(dict(shape=v.z.shape,camera=cam.record()),
                                         fit.SIZE,box,field.shape[:2])
                sample = screen.project(parent.xyz[original.ravel()])[:,:2].reshape(-1,3,2).mean(1)
                incident = fit.face_geometry(mesh.xyz,original)[0]@cam.R.T
                body = v.normal[y,x]
                large = angle(incident,body)>25.
                if key==PARENT:
                    previous = large
                    layers[name],counts = layer(base,f,box,xy,cam,opt.reach,opt,tree,rim[ids],
                                                positions,field,planes)
                both = np.logical_and.reduce([angle(fit.bends.relief.unit(fit.bends.sample(g,sample).astype(float)),body)>25.
                                              for g in (field,c.adjusted)])
                r = directions(planes,tight,wide,area,i[use],j[use],valid,held)
                r["gaps"] = separations(mesh,pairs,group)
                r["body"] = dict(n=len(hit),large=int(large.sum()),new=int((large&~previous).sum()),
                                 resolved=int((~large&previous).sum()),disputed=int((both&large&~previous).sum()))
                r["movementMm"] = np.percentile(abs(points[:,2]-parent.xyz[ids,2])*1000.,
                                                 [95,99,100]).round(5).tolist()
                result[key] = r
            notes[name] = dict(counts,methods=result)
            print(name,counts,flush=True)
    return dict(photo=pin["source"],samples=pin["samples"],
                meshes={k:pin["methods"][k]["mesh"] for k in KEYS},hands=notes,layers=layers)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = measure(read(HERE/PIN))
    if args.check:
        if measured!=read(HERE/FILE):
            raise ValueError("Changed finger contact check")
    else:
        atomic(front.DEST/FILE,encode(measured))
