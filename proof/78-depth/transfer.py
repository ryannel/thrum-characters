"""Apply the bounded solver unchanged to both other control experiments."""
from common import HERE, ROOT, sha, read
from body import body
from control import head,DEST
from depth import optimize


def adapter(v,t,views,maps,*,iterations,settings=None):
    return optimize.solve(v,t,views,maps,width=None if settings is None else settings.width,
                          iterations=iterations)


if __name__=='__main__':
    folder = DEST/'transfer'
    print('Controller',sha(ROOT/'pipeline/depth/optimize.py'))
    body(fit=adapter,dest=folder,prefix='transfer-')
    head(solver=adapter,dest=folder,prefix='transfer-')
    assert read(folder/'precision.json')==read(DEST/'precision.json')
    print('Identical precision to original control')
