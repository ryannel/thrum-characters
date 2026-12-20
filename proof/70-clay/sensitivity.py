"""Camera sensitivity on fixed meshes. This diagnostic never feeds a camera back to fitting."""
import json
import numpy as np
from plates import HERE
from audit import surface
from replay import CACHE,digest
from clay.observations import unpack
from clay.fit import initialise
from clay.project import Camera
from clay import metrics

for name,variant,base in [('orla','dense','69-dense'),('arun','sparse','67-direct')]:
    folder=HERE/name
    panels,pts,meta=unpack(CACHE/(name+'-'+variant))
    initialise(panels,pts,meta['recipe'])
    front=panels['front']
    original=front.cam
    record={}
    for version,path in [('previous',HERE.parent/base/name/'head.glb'),('latest',folder/'clay.glb')]:
        v,t=surface(path)
        rows=[]
        for pitch in range(-10,11,2):
            # Keep the original iris midpoint and a common isotropic scale.
            y=original.y-80*original.scale*np.sin(np.deg2rad(pitch))
            front.cam=Camera(original.x,y,original.scale,0,pitch)
            result=metrics.values(metrics.measure(dict(front=front),v,t))
            rows.append(dict(pitch=pitch,**result))
        record[version]=dict(source=digest(path),measured=rows)
    (folder/'sensitivity.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(name,record['latest']['measured'][3],record['latest']['measured'][5])
