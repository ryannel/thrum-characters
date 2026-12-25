"""Blender-evaluated vertex streams, referenced by point ID and frozen material triangle."""
import json
import numpy as np
from trial import gaze
from study import path_for,region_map
import clay


class Playback:
    def __init__(self,name,actor):
        self.folder=path_for(name,actor)
        self.info=json.loads((self.folder/'playback.json').read_text())
        self.keys=list(self.info['parts'])
        self.frames=self.info['frames']
        self.eyes={k:np.asarray(p) for k,p in self.info['eyes'].items()}
        self.landmarks={k:np.asarray(p) for k,p in self.info['landmarks'].items()}
        self.data={k:np.load(self.folder/f'{k}.npy',mmap_mode='r') for k in self.keys}
        self.parts={}
        self.uv={}
        with np.load(self.folder/'mesh.npz') as mesh:
            for k in self.keys:
                self.parts[k]=(mesh[k+'_bind'],mesh[k+'_tri'])
                self.uv[k]=mesh[k+'_uv']
        self.groups=region_map(self.parts,self.landmarks,self.eyes)
        self.index={k:i for i,k in enumerate(self.keys)}

    def pos(self,f):
        return {k:x[f] for k,x in self.data.items()}

    def scene(self,f,rays=0):
        data=clay.assemble(self.parts,self.pos(f),self.eyes,gaze(self.frames[f]['score']))
        return clay.occluded(data,rays) if rays else data

