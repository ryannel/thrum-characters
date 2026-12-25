"""An expression-only lip correction on live subdivision stencils and fixed arches."""

from dataclasses import replace
from time import monotonic
import numpy as np
from scipy import sparse
from PIL import Image, ImageDraw
from origin_trace import patches
from pose_seed import plates
from archive101 import CACHE
from target import read, write, SUBJECT
from cache100 import valid, ROOT
from outline_run import calibration
from lip_rings import BOOTH
from conform import islands
from perform_views import Face
from perform import change
from oral_stack import Stack, identity
from harness.contour_fit import active_region, cuts
from harness.visible_mouth import MouthCamera, Surface
from harness.sliding_contact import Projection, Bounds, lining
from inspection.records import checksum
from inspection.contacts import classify, by_type
from windows import frame
from plates import label, BG, MUTED
from inspection.exposure_lines import cross, summarize, stations

OUT = ROOT / ".cache/review103"


def mesh_parts(stack, rows):
    mat = np.array([1, 2, 3, 4, 5, 7, 8], dtype="B")[stack.r]
    delta = stack.samples[rows["control/jawOpen"]] - stack.samples[rows["stock/rest"]]
    mat[(stack.r == 4) & (np.linalg.norm(delta[stack.t[:, 0]], axis=1) > 0.05)] = 6
    return mat


def photo(g, bound="likely"):
    return {
        k: getattr(g[k + "_teeth" if k in ("upper", "lower") else k], bound)
        for k in ("whole", "opening", "upper", "lower")
    }


def visibility(pic, part):
    f = np.where(pic.hit >= 0, part[pic.hit], 0)
    return dict(
        whole=pic.regions["whole"],
        opening=pic.regions["opening"],
        upper=f == 5,
        lower=f == 6,
        gum=f == 8,
    )


def compare_rows(planes, path, width=318):
    titles, rows = planes
    n = len(titles)
    h = round(width * 312 / 568)
    canvas = Image.new("RGB", (22 + (width + 4) * n, 52 + len(rows) * (h + 31)), BG)
    g = ImageDraw.Draw(canvas)
    for i, k in enumerate(titles):
        label(g, (10 + i * (width + 4), 11), k, 19, bold=True)
    for i, (tag, cells) in enumerate(rows):
        y = 41 + (h + 31) * i
        label(g, (10, y + 2), tag, 15, MUTED)
        for j, im in enumerate(cells):
            pic = im.crop((16, 44, 584, 356)).resize(
                (width, h), Image.Resampling.LANCZOS
            )
            canvas.paste(pic, (10 + j * (width + 4), y + 23))
    with path.open("xb") as f:
        canvas.save(f, "JPEG", quality=97, subsampling=0)


class Problem:
    def __init__(self, master, stack, actions, levels=(0, 1), lens="recorded"):
        if not len(actions) or len(set(actions)) != len(actions):
            raise ValueError("Check pose names")
        self.master = valid(master)
        self.names = list(actions)
        self.basis = ["Detail " + i.title() for i in self.names]
        self.levels = list(levels)
        self.start = monotonic()
        if not self.levels or sorted(set(self.levels)) != self.levels:
            raise ValueError("Check levels")
        self.stacks = [Stack(stack, master, i) for i in levels]
        stable = self.stacks[-1]
        rows = {k: j for j, (k, state) in enumerate(stable.states)}
        f = Face(master, "angles")
        self.src = f
        self.origin = f.origin
        self.mask = active_region(f.L @ f.rest, f.seam)
        q, _, isl = islands()
        b = np.asarray(BOOTH)
        m = len(f.rest)
        self.size = m
        # Nominal distance across the vermilion rings, measured by topology.
        attr = np.full(m, 12.0)
        internal = np.unique(q[isl == 1])
        attr[internal] = -1.0
        attr[b] = np.arange(b.shape[1])[None, :, None]
        self.ids = mesh_parts(stable, rows)
        op = stable.op
        self.surf = Surface(stable.t, self.ids, op @ attr, op, self.mask)
        self.mat = attr
        self.ops = (sparse.eye(m, format="csr"), f.L)
        self.mobile = np.flatnonzero(self.mask)
        face = f.t[f.r == 0]
        self.skin = face[self.mask[face].any(1)]
        self.hard = f.t[f.r >= 4]
        inner = np.isin(np.arange(m), internal)
        joint = np.isin(np.arange(m), b[:, :2])
        self.inside = (inner[self.skin].sum(1) > 1) | (joint[self.skin].sum(1) == 3)
        mass = np.full(m, 0.08)
        mass[b[:, 1:10]] = 0.20
        self.regions = patches(f)
        mass[self.regions["nose"]] = 5.0
        self.mass = mass
        self.view = {}
        self.cams = {}
        self.groups = {}
        self.cuts = []
        self.receipts = {}
        self.trials = []
        self.constraints = []
        self.orig = []
        cam = calibration("origin2")[1][lens]
        for code, item in f.rec["actions"].items():
            coeffs = self.weights(item["controls"])
            if code in self.names:
                if not np.allclose(
                    coeffs, np.eye(len(actions))[self.names.index(code)]
                ):
                    raise ValueError("Check pose basis")
            elif coeffs.any():
                raise ValueError("Shared reference channel")
        for i, k in enumerate(actions):
            j = rows["pose/" + k + "/1"]
            state = f.rec["actions"][k]["controls"]
            if stable.states[j][1] != state:
                raise ValueError("Check stack state")
            p = change(f.keys, state) + f.origin
            self.orig.append(p[:m])
            self.view[k] = stable.samples[j].astype(float) + f.origin
            self.cams[k] = []
            for s, g, x in plates(k):
                if s.bearing in cam:
                    if lens == "recorded" and not np.allclose(
                        s.camera.project(p[:m]), cam[s.bearing].project(p[:m])
                    ):
                        raise ValueError("Camera changed")
                    s = replace(s, camera=cam[s.bearing])
                elif lens != "recorded":
                    continue
                self.cams[k].append(MouthCamera(s, g))
                self.groups[k, s.bearing] = g
                self.receipts[k + "_" + s.bearing] = [s.source, x]
            support = lining(
                p[:m], self.skin, self.inside, self.mask, self.ops, p, self.hard
            )
            self.constraints.append(support)
        self.orig = np.stack(self.orig)

    def close(self):
        for st in self.stacks:
            st.close()

    def weights(self, state):
        c = np.array([state.get(n, 0.0) for n in self.basis], float)
        if not np.isfinite(c).all() or c.min() < -0.00001 or c.sum() > 1.00001:
            raise ValueError("Check weight range")
        return c

    def pose(self, k, d):
        p = self.view[k].copy()
        p[: self.surf.n] += self.surf.op @ d[self.mask]
        return p

    def read(self, delta, wet=1.0, dry=1.0, profile=1.0, oblique=1.0, extra=None):
        mat = []
        vec = []
        log = {}
        for i, k in enumerate(self.names):
            p = self.pose(k, delta[i])
            rows = []
            log[k] = {}
            for c in self.cams[k]:
                s = c.shot
                name = s.bearing
                amount = 1.0 if name == "front" else oblique
                x, stats = self.surf.rows(
                    c, p, delta[i, self.mask], wet=wet, dry=dry, profile=profile
                )
                g = self.groups[k, name]
                screen = self.surf.project(c, p)
                parts = visibility(screen, self.ids)
                if name in ("front", "low") and g["opening"].likely.sum() > 20:
                    cols = stations(g["opening"].likely, s.plane.step)
                    stats["motion"] = summarize(cross(parts, cols, s.plane.step))
                if extra is not None:
                    extension = extra(self, k, c, g, p, screen, delta[i, self.mask])
                    x.extend(extension)
                rows.extend([(a * amount, b * amount) for a, b in x] if amount else [])
                log[k][name] = stats
            if not rows:
                raise ValueError("No visible constraint")
            mat.append(sparse.vstack([row for row, y in rows]))
            vec.extend([y for row, y in rows])
            print(
                k,
                *[
                    name
                    + " "
                    + ",".join(
                        "%2.0f" % (v.get(what, {}).get("dice", -0.01) * 100)
                        for what in ("opening", "whole", "profile")
                    )
                    for name, v in log[k].items()
                ],
                "central",
                *[
                    v["motion"][b]["median"]
                    for v in log[k].values()
                    if "motion" in v
                    for b in ("above", "lower_visible")
                ],
                flush=True
            )
        return (sparse.block_diag(mat, format="csr"), np.concatenate(vec)), log

    def render(self, out, delta):
        for i, k in enumerate(self.names):
            p = self.pose(k, delta[i])
            cases = []
            for c in self.cams[k]:
                s = c.shot
                imgs = [Image.fromarray(s.rgb)]
                for v, light in [(self.view[k], -44), (p, -44), (p, 66)]:
                    imgs.append(
                        frame(
                            s.plane, s.camera, v, self.surf.tri, self.surf.part, light
                        )
                    )
                cases.append((s.bearing, imgs))
            compare_rows(
                (["Reference", "Reopened", "Candidate", "Relit"], cases),
                out / (k + ".jpg"),
            )

    def verify(self, delta, selected=None, add=True):
        failures = {}
        tick = monotonic()
        for st in self.stacks:
            op = st.op[:, self.mask]
            changes = (
                op @ delta[:, self.mask].transpose(1, 0, 2).reshape(self.mask.sum(), -1)
            ).reshape(op.shape[0], len(delta), 3)
            count = 0
            for i, (key, state) in enumerate(st.states):
                if selected is not None and key not in selected:
                    continue
                w = self.weights(state)
                if not w.any():
                    continue
                p = st.samples[i].astype(float)
                trial = p.copy()
                trial[: op.shape[0]] += np.einsum("i,kij->kj", w, changes)
                contact = classify(st.r, st.tree.pairs(trial))[0]
                count += 1
                if len(contact):
                    failures[(st.level, key)] = by_type(st.r, contact)
                    if add:
                        self.cuts.append(cuts(p, st.t, contact, op).combination(w))
            self.trials.append(
                dict(
                    level=st.level,
                    receipt=st.receipt,
                    n=count,
                    failures={b: v for (a, b), v in failures.items() if a == st.level},
                )
            )
        print(
            "checked",
            len(failures),
            list(failures.items())[:2],
            round(monotonic() - tick, 2),
            flush=True,
        )
        return {k for a, k in failures}

    def optimize(
        self, eq, d, *, steps=100, smooth=1.0, limit=0.55, penalty=(9.0, 15.0), hold=1.0
    ):
        active = [
            c.restrict(delta[self.mask], 0.67).combination(np.eye(len(self.names))[i])
            for i, (c, delta) in enumerate(zip(self.constraints, d))
        ]
        mass = self.mass.copy()
        for tag in ("upper", "lower"):
            mass[self.regions[tag]] *= hold
        obj = Projection(
            self.orig,
            self.skin,
            self.mask,
            Bounds.stack(active + self.cuts),
            mass,
            smooth=smooth,
            limit=limit,
            penalty=penalty,
            extra=eq,
        )
        v, status = obj.solve(np.zeros_like(d), iterations=steps, initial=d)
        print(
            "proposal",
            status,
            round(float(np.max(np.linalg.norm(v, axis=-1))), 3),
            flush=True,
        )
        return v, status
