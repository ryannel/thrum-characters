"""Known surface with narrow relief, a broad error and a periodic reading error."""
import numpy as np
from h3_patch_fit import patches,face_geometry,turns
from depth.section import Portrait


def fixture(k=.34):
    y,x = np.indices((129,145))
    c = Portrait(np.eye(3),1100.,[72.,64.,0.],[48.,51.],k)
    h = patches.ray_height
    # In pitch units a narrow ridge stands on a shallow curved surface.
    ridge = np.exp(-.5*((y-61.-3.*np.cos(x/27.))/1.55)**2)
    truth = 80.+.12*x-.0009*(y-64.)**2+.32*ridge
    error = 1.65*np.exp(-((x-77.)**2+(y-61.)**2)/(2.*21.**2))
    phase = np.sin(np.pi*.25*(x+y))
    z,target,single,repeated = (h.decode(c,u/c.scale) for u in
                                (truth+error,truth,truth+1.25*phase,truth+.12*phase))
    vertex = np.arange(x.size).reshape(x.shape)
    chart = np.column_stack((x.ravel(),y.ravel(),z.ravel()))
    a,b,d,e = [q.ravel() for q in (vertex[:-1,:-1],vertex[1:,:-1],
                                  vertex[:-1,1:],vertex[1:,1:])]
    faces = np.vstack((np.column_stack((a,b,d)),np.column_stack((b,e,d))))
    planes = face_geometry(c.unproject(chart),faces)[0]
    v,u = np.gradient(truth)
    n = np.stack((-u,v,1.-k*((x-c.center[0])*u+(y-c.center[1])*v)/c.scale),axis=2)
    n /= np.linalg.norm(n,axis=2,keepdims=True)
    env = turns.ramp(np.minimum.reduce((x,y,x.max()-x,y.max()-y)),4.,20.)
    args = dict(camera=c,chart=chart,faces=faces,planes=planes,vertex=vertex,z=z,
                first=single,repeated=repeated,normal=n,envelope=env,tight=n[env>0.])
    return args,target


def inspect(case,truth):
    y,x = np.indices(truth.shape)
    use = case["envelope"]>=1.
    # Measure the raised feature along its centre against the same flanks.
    u = np.arange(30,115)
    j = np.rint(61.+3.*np.cos(u/27.)).astype(int)
    def score(z):
        d = (z-truth)*1000.
        band = np.exp(.25j*np.pi*(x+y))
        relief = z[j,u]-.5*(z[j+5,u]+z[j-5,u])
        return dict(absoluteMm=np.percentile(abs(d[use]),[50,95,100]).round(6).tolist(),
                    ridgeUm=round(float(np.median(relief))*1.e6,5),
                    phaseUm=round(float(abs(np.mean((d*band)[use])))*2000.,5))
    result = dict(truth=score(truth),single=score(case["first"]),start=score(case["z"]))
    for label,guard,limit in (("range",False,0.),("angles",True,0.),("joint",True,1.)):
        ids,z,_ = patches.fit(**case,protect=guard,trust=limit)
        adjusted = case["z"].copy()
        adjusted.ravel()[ids] = z
        result[label] = score(adjusted)
    return result


def disagreement(k=.34):
    """Both depth predictors hallucinate the same smooth bump on true relief."""
    case,z = fixture(k)
    y,x = np.indices(z.shape)
    bad = z+.004*np.exp(-((x-77.)**2+(y-61.)**2)/(2.*14.**2))
    chart = case["chart"].copy()
    chart[:,2] = z.ravel()
    planes = face_geometry(case["camera"].unproject(chart),case["faces"])[0]
    return dict(case,chart=chart,z=z,first=bad,repeated=bad,planes=planes),z


def controls():
    return {key:inspect(*fixture_fn()) for key,fixture_fn in
            (("parallel",lambda:fixture(0.)),("perspective",fixture),("falsePeak",disagreement))}


if __name__=="__main__":
    for key,value in controls().items():
        print(key,value)
