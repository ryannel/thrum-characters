"""Separate a repeating four-pixel range error from a feature common to all shifts.

Diagnostic only. Neither the sensor inputs nor the fitted surface is changed.
"""
import argparse
import numpy as np
from h3_sample_review import start, HERE, read, front, atomic, encode
from h3_front_resolution import resize, register
from depth.rays import interior

PIN = "joint-phase.json"


def predict(others):
    """Estimate the missing phase's oscillation from the three other shifts.

    Input order is cyclic +1, +2, +3 from the missing phase. The term in
    quadrature changes sign across the two diagonals. The alternating term
    changes sign along each axis. A common height field cancels exactly.
    There are no predictions within two pixels of the boundary.
    """
    if (others.ndim!=3 or len(others)!=3 or min(others.shape[1:])<5 or
            not np.isfinite(others).all()):
        raise ValueError("Expected three registered depth predictions")
    one,two,three = others.astype(float)
    b = .5*(one-three)
    primary = .25*(b[1:-1,:-2]-b[1:-1,2:]-b[:-2,1:-1]+b[2:,1:-1])
    residual = .5*((two-.5*(one+three))[1:-1,1:-1]+primary)
    adjacent = .25*(residual[:-2,1:-1]+residual[2:,1:-1]+residual[1:-1,:-2]+residual[1:-1,2:])
    out = np.zeros_like(one)
    out[2:-2,2:-2] = primary[1:-1,1:-1]+.5*(residual[1:-1,1:-1]-adjacent)
    return out


def spectrum(delta, held):
    """Total squared error by frequency over complete, non-overlapping 4x4 tiles."""
    if delta.ndim!=2 or delta.shape!=held.shape or held.dtype!=bool:
        raise ValueError("Check phase support")
    h,w = np.array(delta.shape)//4
    def blocks(v):
        return v[:4*h,:4*w].reshape(h,4,w,4).transpose(0,2,1,3)
    a = blocks(delta)[blocks(held).all(axis=(2,3))]
    if not len(a) or not np.isfinite(a).all() or not a.any():
        raise ValueError("No complete blocks with a measurable difference")
    power = (abs(np.fft.fft2(a))**2).sum(axis=0)
    power /= power.sum()
    return dict(blocks=len(a),diagonal=round(float(power[1,3]+power[3,1]),7),
                alternating=round(float(power[2,2]),7),constant=round(float(power[0,0]),7))


def analyze():
    solver,pins,_,token,_ = start("feather")
    v = solver.standard
    y,x = np.ogrid[:len(v.z),:v.z.shape[1]]
    held = interior(v.valid,8)&((x//48+y//48)%2==1)
    fields = []
    for i in range(4):
        z = solver.data["pointmap"+str(i)][:,:,2]
        (k,b),_ = register(z,v)
        fields.append(resize(z,v.z.shape).astype(float)*k+b)
    raw = np.stack(fields)
    mean = raw.mean(axis=0)
    def errors(d):
        mm = abs(d[held])*1000.
        return dict(mm=np.percentile(mm,[50,95]).round(6).tolist(),within1=int((mm<=1.).sum()))
    result = []
    predictions = []
    for i in range(4):
        others = np.roll(raw,-i,axis=0)[1:]
        correction = predict(others)
        predictions.append(correction)
        d = raw[i]-mean
        result.append(dict(shift=i,frequency=spectrum(d,held),before=errors(d),
                           after=errors(d-correction),opposite=errors(d+correction)))
    if np.max(abs(np.mean(predictions,axis=0)))>1.e-12:
        raise ValueError("Correction changed the four-pass mean")
    return dict(source=pins["image.png"],samples=token,shape=list(v.z.shape),
                held=int(held.sum()),matchesFirst=errors(raw[0]-v.z),shifts=result)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = analyze()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Phase prediction changed")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("Held pixels",measured["held"],measured["shifts"][0])
