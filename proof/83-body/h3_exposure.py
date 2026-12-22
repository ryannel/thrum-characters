"""Prompt comparisons at the same seed from the same signed sheet and pose.

The control graph is a wiring reference only. The worker receives just the
two original inputs. Keep each take in its own lease and output directory.
"""
import argparse
from pathlib import Path

from h3_framed import Front, HOME, h3, read, graph_hash, TAKES as BASE


class Wording(Front):
    def plan(self):
        plan=super().plan()
        # Validate before provisioning. The worker independently checks its
        # actual graph before submitting anything.
        graph=read(HOME/BASE["bones"].NAME/"graph.json")
        if graph_hash(graph)!=BASE["bones"].GRAPH:
            raise ValueError("Restore the control wiring")
        graph["MiniMaxH3ImageConditioning.0"]["inputs"]["prompt"]=self.PROMPT
        graph["SaveImage.0"]["inputs"]["filename_prefix"]=self.NAME
        if graph_hash(graph)!=self.GRAPH or self.INPUTS!=BASE["bones"].INPUTS:
            raise ValueError("Different capture conditions")
        plan["files"]["h3_exposure.py"]=h3.digest(Path(__file__))
        return plan


AXIS=(
    "The adult woman shown in the four views of <Picture 1> is <Subject 1>. The pose and camera in "
    "<Picture 2> are <Subject 2>. The target image is a single unretouched full-length colour "
    "photograph of <Subject 1> from the front. Keep her exact likeness, expression, natural "
    "complexion and body proportions. Use <Subject 2> only for the pose, viewpoint and framing. Both "
    "feet are planted apart and the fingers are spread. Hairless scalp, bare brows and lash-free "
    "lids. Both eyes are open with visible irises, pupils, whites and natural lid folds. Flush matte "
    "blue pigment fully covers the chest in two round patches and the pelvis in a low tapered patch "
    "ending a hand’s breadth below the navel, with opaque centres and softly feathered edges. Soft "
    "neutral daylight from directly behind the camera lights both sides equally. Diffuse fill from "
    "below reaches under the chin. Both cheeks and the front of the neck are the same brightness. "
    "Fine irregular skin texture and subtle colour variation, matte and free of glare. Featureless "
    "near-white background. Full-frame camera, 85 mm at f/8, sharp from head to toe."
)

TAKES={
    "axis":Wording("axis48","1513db34258819aed5218c7d526901bdbaa19a630a2928f5d8c0a7522d7478bf",AXIS),
}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("take",choices=TAKES)
    action=cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan",action="store_true")
    action.add_argument("--render",action="store_true")
    action.add_argument("--check",action="store_true")
    args=cli.parse_args()
    job=TAKES[args.take]
    if args.render:
        job.submit()
    elif args.plan:
        print(job.plan())
    else:
        print("Verified",job.NAME,job.check(HOME/job.NAME)["sha256"])
