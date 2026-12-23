"""Show a photo contour trial beside its parent without changing the saved sculpt."""
import argparse
import tempfile
from pathlib import Path
import numpy as np
from h3 import digest,SIZE
from h3_front_sections import (read,read_build,BANK,HOME,HERE,Cache,sealed,atomic,encode)
from h3_native_outline import (current,front,original,Surface,silhouette,compare,read_photo,
                                patch,FILE,files,TRIALS,solve)
from depth.section import raster_camera
from depth.rays import face_geometry
from h3_front_observe import angle

PIN="native-study.json"
CHOICE="protected"


def probes(st):
    """Check Three.js ray and shading readouts using the offline rasteriser."""
    mesh=st.mesh
    camera=st.view.camera.resample(SIZE[0]/st.mask.shape[1])
    vertices=camera.project(mesh.xyz)
    axes=mesh.axes()@camera.R.T
    result={}
    for key,pixel in dict(chin=[2828,1424],eye=[2941,881],background=[120,120]).items():
        centre=vertices.copy()
        centre[:,:2]-=pixel
        hit,bc,z=raster_camera(camera,centre,mesh.faces,1,1)
        item=result[key]=dict(xy=pixel,triangle=int(hit[0,0]))
        if item["triangle"]<0:
            continue
        face=mesh.faces[item["triangle"]]
        tri=face_geometry(mesh.xyz,face[None])[0][0]@camera.R.T
        clay=np.r_[1.-bc.sum(),bc[0,0]]@axes[face]
        clay/=np.linalg.norm(clay)
        item.update(heightMm=round(1000.*float(z[0,0]),4),triangleNormal=tri.round(6).tolist(),
                    clayNormal=clay.round(6).tolist(),angle=round(float(angle(tri[None],clay[None])[0]),4))
    return result


def publish(summary,choice=CHOICE):
    base=read(HERE/"offset-study.json")
    book=read_build(BANK,base["report"])
    study=book["front"]
    m=study["nativeMaps"]
    check=m["inspection"]
    st=current(study["choice"])
    if (study["choice"]!="hinges" or summary["mesh"]!=check["mesh"] or
            summary["stats"]["alpha"]!=m["outline"] or
            any(summary[k]!=v for k,v in st.receipt.items())):
        raise ValueError("Check the original sculpt, camera, inputs and opacity")
    row=summary["methods"][choice]
    path=front.DEST/"native"/row["mesh"]
    p=patch(st)
    photo=read_photo(st,p)
    model,info=solve(st,p,photo,**TRIALS[choice])
    cache=Cache(HOME,False)
    if not path.is_file():
        path.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            file=Path(tmp)/"trial.glb"
            model.export(file,st.support)
            if digest(file)+".glb"!=row["mesh"]:
                raise ValueError("Different rebuilt trial")
            atomic(path,file.read_bytes())
    if digest(path)+".glb"!=row["mesh"] or info!=row["info"]:
        raise ValueError("Changed trial")
    mesh,flags=Surface.reload(path)
    if (not np.array_equal(mesh.faces,st.mesh.faces) or not np.array_equal(mesh.xyz,model.xyz) or
            not np.array_equal(mesh.prior,st.mesh.prior) or not np.array_equal(flags,st.support)):
        raise ValueError("Different exported trial")
    v=st.view
    locked=st.mask&v.valid
    fitted=front.geometry(v,st.mask,int((v.valid&~st.mask).sum()))
    topology,chart=files.verify(fitted,mesh,st.z)
    hit,_,z=v.render(mesh.xyz,mesh.faces)
    if (topology!=row["topology"] or chart!=row["chart"] or int(locked.sum())!=row["locked"]
            or not np.array_equal(hit[locked],st.hit[locked]) or not np.array_equal(z[locked],st.z[locked])):
        raise ValueError("Different first hits")
    paths=read_build(HOME,check["paths"])
    old=silhouette(st,st.mesh)
    trial=silhouette(st,mesh)
    counts=compare(photo,old,trial)
    if counts!=row["outline"] or paths["sculpt"]!=original.contour(old) or paths["photo"]!=original.contour(photo.image>=128):
        raise ValueError("Different native projections")
    if counts["frame"]["cutSubject"] or counts["frame"]["extendOutside"]:
        raise ValueError("A prior photo agreement was lost")
    def pixels(mask):
        # Sparse row-major photo indices. Never paint a change by interpolating
        # two different silhouettes or resampling the displayed normal field.
        return np.flatnonzero(mask).tolist()
    changes=dict(removed=pixels(old&~trial),added=pixels(trial&~old))
    check["trial"]=dict(base=check["mesh"],alpha=m["outline"],mesh=cache.blob(path.read_bytes(),"glb"),
        paths=sealed(cache,dict(paths,contour=original.contour(trial),**changes)),changes=True,
        regions=counts,moved=info["moved"],locked=row["locked"])
    return dict(base,report=sealed(Cache(BANK,False),book),probes=probes(st),trial=choice)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=publish(read(HERE/FILE))
    if args.check:
        if result!=read(HERE/PIN):
            raise ValueError("Changed trial review")
    else:
        atomic(front.DEST/PIN,encode(result))
    print("Contour trial",result["report"],flush=True)
