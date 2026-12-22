"""Spend extra triangles on coherent bends, with one optional incidence check."""
import numpy as np

from h3_edge_detail import read
from depth.integration import lines, turns


def evidence(study, *, incidence):
    cam = study.trial.view.camera
    shape = study.trial.view.z.shape
    gates = {key:lines.confidence(field,np.linalg.norm(field,axis=2)>.8)
             for key,(field,_,_) in study.fields.items()}
    def weight(name,box,points):
        w = read(gates[name],points,shape,box)
        if incidence:
            normal = read(study.fields[name][0],points,shape,box)
            w *= turns.ramp(lines.facing(cam,points,normal),.6,.95)
        return w
    return weight
