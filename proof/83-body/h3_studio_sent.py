"""Direct prompt variants with the three reference files from the signed crop study."""
import argparse
from pathlib import Path

from h3_focus import Focus, TAKES as FOCUSED
from h3_framed import h3

# Correct five spelling errors and use opaque swim covers for this face study.
STUDIO=(
    "The adult woman shown in the four views of <Picture 1> is <Subject 1>. <Picture 3> is a "
    "close-up of <Subject 1>'s face. The pose and camera in <Picture 2> are <Subject 2>. The target "
    "image is a single unretouched full-length professional colour photograph of <Subject 1> from "
    "the front. Keep her exact likeness, expression, natural complexion, freckles and body "
    "proportions. Use <Subject 2> only for the pose, viewpoint and framing. Both feet are planted "
    "apart and the fingers are spread. Hairless scalp, hairless brows and lash-free lids. Both eyes "
    "are open with visible irises, pupils, whites and natural lid folds. She wears two round, "
    "opaque matte blue adhesive swim covers over the chest and matching opaque seamless swim "
    "briefs, flush and non-compressive. Flat, even and soft neutral lighting eliminates "
    "all shadows. Fine irregular skin texture and subtle colour variation, matte and free of glare. "
    "Featureless near-white background. Full-frame camera, 85 mm at f/8, sharp from head to toe."
)


class Matched(Focus):
    def plan(self):
        plan=super().plan()
        control=FOCUSED["focus"]
        if (self.INPUTS!=control.INPUTS or
                dict(self.specification(),prompt=control.PROMPT)!=control.specification()):
            raise ValueError("Check the fixed face, sheet, pose and seed")
        plan["files"]["h3_studio.py"]=h3.digest(Path(__file__))
        return plan


TAKES={
    "studio":Matched("studio48","98aaec1244705a916ba5300ab76c7227b3c1821f61590f5453e90a33bd66d27e",STUDIO),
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
        print("Verified",job.NAME,job.check(job.HOME/job.NAME)["sha256"])
