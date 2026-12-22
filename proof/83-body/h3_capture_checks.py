"""Fixed native windows of Revised for testing. Never imported by the solver."""
from dataclasses import dataclass

import numpy as np

from h3_capture_fit import crop_pair
from h3_front_observe import calibrate, unit
from h3_review_detail import REGIONS
from h3_transfer_audit import chord_record, direction_score
from h3_window_audit import core_pixels, in_box


@dataclass
class Control:
    box: list
    mask: np.ndarray
    whole: tuple
    local: tuple
    stats: dict
    whole_mask: np.ndarray
    local_mask: np.ndarray
    wide: np.ndarray
    adjusted: np.ndarray
    rotation: list
    core: np.ndarray
    inner: np.ndarray

    def score(self, prediction, seen):
        """Raw first. Also allow one fixed rotation shared by all predictions."""
        seen=seen & (np.linalg.norm(prediction,axis=-1)>.0001)
        return dict(raw=direction_score(prediction,self.wide,self.core,seen),
                    aligned=direction_score(prediction,self.adjusted,self.core,seen),
                    detail=chord_record(prediction,self.adjusted,self.inner,seen))


def prepare(folder, arrays, plan, part):
    suffix=REGIONS[part][0]
    jobs=plan["jobs"]
    box,whole,local,mask,stats,m1,m2=crop_pair(folder,arrays,jobs,suffix)
    expanded=jobs["held"+suffix]["box"]
    wide=unit(in_box(arrays["held"+suffix],expanded,box,mask.shape))
    # The target lives in the whole-body camera. The two tight crops
    # can agree closely with each other while both have a different tilt.
    matrix,fit=calibrate(whole[0],wide,mask)
    y,x=np.indices(mask.shape)
    # Use blocks excluded from the one rigid alignment. Both endpoints
    # of each 4- or 12-pixel chord stay within that same validation block.
    core=core_pixels(mask,12)&((x//96+y//96)%2==1)
    inner=core&(x%96>=6)&(x%96<90)&(y%96>=6)&(y%96<90)
    return Control(box,mask,whole,local,stats,m1,m2,wide,wide@matrix.T,fit["rotvecDeg"],core,inner)
