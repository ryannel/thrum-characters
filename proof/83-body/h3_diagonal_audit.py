"""Audit new diagonals on another grid and cross-check large misses at the same ray."""
import argparse
import cv2
import numpy as np

from h3_diagonal_review import experiment, PIN, LABELS, squares, solve, read, HERE, front, atomic, encode
from h3_edge_audit import compare, sealed, face_geometry, read_build, HOME
import h3_fan_audit as adjacent
import h3_direction_checks as directions

FILE = "diagonal-checks.json"
MENU = "diagonal-study.json"


def audit(study,pin):
    _,original,support = front.restore(study.base["methods"]["cycle"])
    v = study.trial.view
    cells = squares(study,original)
    normal_check = adjacent.comparisons(study,pin)
    crops = directions.samples(study,original)
    dense = directions.dense(v,cells,study.solver.data["normal1536"])
    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = normal_check(cache,key,item,row,mesh,marks,hit,height)
        if key in LABELS:
            expected,_,_,info = solve(study,original,support,cells,key)
            ref = pin["methods"]["cycle"]
            if (not np.array_equal(mesh.xyz,original.xyz) or not np.array_equal(marks,support) or
                    not np.array_equal(mesh.faces,expected.faces) or row["diagnostic"]["detail"]!=info or
                    any(pin["methods"][key][k]!=ref[k] for k in ("depth","offset","eyes","spots","regions"))):
                raise ValueError("A diagonal changed sample positions, support or local detail")
            stats["diagonal"] = info
        normals = face_geometry(mesh.xyz,mesh.faces)[0] @ v.camera.R.T
        stats["dense"] = dense(mesh,normals)
        code,check = crops.inspect(normals[hit[crops.measured]])
        ok,png = cv2.imencode(".png",code,[cv2.IMWRITE_PNG_COMPRESSION,6])
        if not ok or not np.array_equal(cv2.imdecode(png,cv2.IMREAD_UNCHANGED),code):
            raise ValueError("Lossy crop test map")
        check["image"] = cache.blob(png.tobytes(),"png")
        stats["directions"] = check
        qa = read_build(HOME,item["quality"])
        field = qa["steps"][item["build"]]["Front"]
        field["directions"] = {k:check[k] for k in ("image","available","held","resolved","confirmed")}
        item["quality"] = sealed(cache,qa)
        return stats
    return inspect


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = experiment()
    pin = read(base/PIN)
    measurements,paper = compare(pin,study=study,refined=("cycle",*LABELS),
                                 adjacent=audit(study,pin))
    if args.check:
        if measurements!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Registered comparison changed")
    else:
        atomic(front.DEST/FILE,encode(measurements))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
