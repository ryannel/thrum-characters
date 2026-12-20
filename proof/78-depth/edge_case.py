"""Trace the single largest depth jump after taking a protected step."""
from common import CACHE,read,sha,save,np
from free import problem
from relative_control import FOLDER
from clay.verify import Rig


def run():
    _,_,t,obs,_,target,_ = problem()
    data = dict(goal=target)
    files = {}
    for trial in ('unfiltered','bounded'):
        file = CACHE/f'relative-{trial}.glb'
        files[trial] = sha(file)
        assert files[trial]==read(FOLDER/(trial+'.json'))['sha256']
        data[trial] = Rig(file).parts['Skin'][0]

    def error(o):
        h,_,z = o.render(data['unfiltered'],t)
        return np.where(o.valid & (h>=0),np.abs(z-o.z),0.)

    view = max(obs[:-1],key=lambda o:error(o).max())
    delta = error(view)
    y,x = np.unravel_index(delta.argmax(),delta.shape)
    patch = np.s_[y-1:y+2,x-1:x+2]
    assert view.valid[patch].all()
    limit = read(FOLDER/'bounded.json')['exported'][view.name]['depth']['tolerance']
    record = dict(glb=files,camera=view.camera.record(),view=view.name,
                  pixelXY=[x,y],worst=delta[y,x],tolerance=limit,renders={})
    for name,p in data.items():
        h,_,z = view.render(p,t)
        assert (h[patch]>=0).all()
        record['renders'][name] = dict(triangles=h[patch],rangeMm=z[patch],
                    vertices=t[h[y,x]],errorMm=z[patch]-view.z[patch])
        print(name,view.name,x,y,'face',h[y,x],'range',z[y,x],'error',z[y,x]-view.z[y,x])
    a,b,c = record['renders'].values()
    assert a['triangles'][1,1]!=b['triangles'][1,1] and np.intersect1d(a['vertices'],b['vertices']).size==0
    assert a['triangles'][1,1]==c['triangles'][1,1] and np.max(abs(c['errorMm']))<=limit
    save(FOLDER/'edge.json',record)


if __name__=='__main__':
    run()
