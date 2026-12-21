"""Generate variant composition guides from the same unpainted, reloaded form."""
from form_review import ROOT, Surface, project, paint_form, h3, bank, VIEWS, Image, np, SCALE, FLOOR


def compose(view, variant):
    source = ROOT / "reference.glb"
    record = bank.read(h3.HERE/"form-summary.json")["form"]
    if h3.digest(source) != record["mesh"]:
        raise ValueError("Restore the mannequin GLB")
    mesh,_ = Surface.reload(source)
    visible,n,z,p = project(mesh,view,True)
    if variant in ("blank","pale"):
        # Suppress the design of the template's face. Preserve the silhouette, ears
        # and direction of the nose in the profile by leaving visibility untouched.
        t=FLOOR-p[:,1]/SCALE
        mix=np.clip((275-t)/32,0,1)
        n[visible]=n[visible]*(1-mix[:,None])+[0,0,1]*mix[:,None]
    else:
        raise ValueError(variant)
    image=paint_form(visible,n,z,p,"labels",guide=True)
    if variant=="pale":
        blue=image[:,:,2]>image[:,:,0]
        image[blue]=np.rint(.55*image[blue]+.45*190).astype("uint8")
    return image


def publish():
    for view in VIEWS:
        for variant in ["blank","pale"]:
            path=ROOT/f"{view}_{variant}.png"
            Image.fromarray(compose(view,variant)).save(path)
            print(path.name,h3.digest(path),flush=True)


if __name__=="__main__":
    publish()
