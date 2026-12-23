"""Private CPU benchmark of the MARCUS 3DMM initialization, with local 5-point alignment."""

import os

os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
import sys, json, time, types, subprocess
import numpy as np
from scipy.io import loadmat
from PIL import Image, ImageDraw
import torch, cv2
from deps import CACHE, ROOT, CODE, sha, NEEDED

SOURCE = CACHE / "upstream"
TOPO = CACHE / "assets/topo"


def dependency():
    if (
        subprocess.check_output(
            ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True
        ).strip()
        != CODE
    ):
        raise ValueError("Wrong code revision")
    subprocess.run(
        ["git", "-C", str(SOURCE), "diff", "--quiet", "HEAD", "--", "longcat_image"],
        check=True,
    )
    metadata = json.loads((CACHE / "inputs.json").read_text())
    for k in NEEDED:
        if sha(CACHE / k) != metadata[k]:
            raise ValueError(k)
    # Import the three self-contained research modules. Do not initialize
    # their UI, tensor flow detector, super-resolution or captioner.
    pkg = types.ModuleType("parametric")
    pkg.__path__ = [str(SOURCE / "longcat_image/face3d_recon")]
    sys.modules[pkg.__name__] = pkg
    from parametric.parametric_face_model import ParametricFaceModel
    from parametric.recon_network import ReconNetWrapper

    model = ParametricFaceModel(str(TOPO / "hifi3dpp_model_info.mat"), device="cpu")
    dims = {k: getattr(model, k) for k in ("id_dims", "exp_dims", "tex_dims")}
    net = ReconNetWrapper(
        fc_dim_dict=dims,
        pretrain_model_path=CACHE / "ckpts/deep3d_model/epoch_latest.pth",
        device="cpu",
    )
    net.eval()
    return model, net


def unwrap(img, p, proj, norm):
    lookup = loadmat(TOPO / "unwrap_1024_info.mat")
    tri = lookup["uv_idx_v_idx"].astype(int)
    weights = lookup["uv_idx_bw"].astype("f")
    valid = cv2.imread(str(TOPO / "unwrap_1024_info_mask.png"), 0) > 127
    tri[~valid] = 0
    xy = (proj[tri] * weights[:, :, :, None]).sum(2)
    eligible = np.zeros(img.shape[:2], "uint8")
    cv2.fillConvexPoly(eligible, cv2.convexHull(np.int32(p[:468])), 1)
    from orbital import RINGS

    for upper, lower, _ in RINGS:
        cv2.fillPoly(eligible, [np.int32(p[upper + lower[-2:0:-1]])], 0)
    cv2.fillConvexPoly(
        eligible, cv2.convexHull(np.int32(p[[78, 308, 13, 14, 81, 311]])), 0
    )
    allowed = cv2.remap(eligible, xy, None, cv2.INTER_NEAREST) > 0
    allowed &= ((norm[tri, 2] > 0.1) * weights).sum(2) > 0.65
    photo = cv2.remap(img, xy, None, cv2.INTER_LINEAR)
    photo[~(valid & allowed)] = 0
    # Preserve the reviewed central mask and erode silhouette uncertainty.
    band = cv2.imread(str(TOPO / "minor_valid_front_mask_v3.png"), 0)
    kernel = np.ones((12, 12), "uint8")
    inner = cv2.erode(
        np.uint8((allowed & valid) | (cv2.resize(band, (1024, 1024)) > 128)), kernel
    )
    photo[inner == 0] = 0
    return photo, xy


def points5(pt):
    return np.vstack([pt[[33, 133]].mean(0), pt[[263, 362]].mean(0), pt[[4, 61, 291]]])


@torch.no_grad()
def run(name, model, net):
    from parametric.renderer import compute_224projXY_norm_by_pin_hole
    from preprocess_func import (
        POS,
        extract_lm5_from_lm68,
        resize_crop_img,
        trans_projXY_back_to_ori_coord,
    )
    from compare import profile, references, render

    start = time.monotonic()
    folder = CACHE / name
    folder.mkdir(exist_ok=True)
    control = ROOT / ".cache/take84" / name
    path = control / "front.png"
    img = Image.open(path).convert("RGB")
    p = np.asarray(json.loads((control / "front.points.json").read_text())["points"])[
        :, :2
    ]
    pts = points5(p)
    pts[:, 1] = img.height - 1 - pts[:, 1]
    ref5 = extract_lm5_from_lm68(loadmat(TOPO / "similarity_Lm3D_all.mat")["lm"])
    t, s = POS(pts, ref5)
    params = np.r_[img.size, 102 / s, t.ravel(), 224]
    crop = resize_crop_img(img, params)
    prediction = net(
        torch.tensor(np.array(crop), dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
    )
    face, identity = model.compute_shape(prediction["id"], prediction["exp"])
    points, norm = compute_224projXY_norm_by_pin_hole(
        {"v": face, "f_v": model.head_buf, "v_f": model.point_buf},
        prediction["angle"],
        prediction["trans"],
        10.0,
        1015.0,
    )
    proj = trans_projXY_back_to_ori_coord(points[0].numpy(), params)
    uv, xy = unwrap(np.asarray(img), p, proj, norm[0].numpy())
    Image.fromarray(uv).save(folder / "masked.png")
    f = model.head_buf.numpy()
    landmarks = model.keypoints.numpy()
    pupil = extract_lm5_from_lm68(identity[0].numpy()[landmarks])
    scale = 62.5 / np.linalg.norm(pupil[0] - pupil[1])
    v = (identity[0].numpy() - pupil[:2].mean(0)) * scale
    expr = (face[0].numpy() - pupil[:2].mean(0)) * scale
    mean = model.mean_shape.numpy().reshape(-1, 3)
    anchors = extract_lm5_from_lm68(mean[landmarks])
    template = (mean - anchors[:2].mean(0)) * (
        62.5 / np.linalg.norm(anchors[0] - anchors[1])
    )
    np.savez(
        folder / "param.npz",
        v=v,
        f=f,
        expr=expr,
        template=template,
        uv=model.vt_list.numpy(),
        ft=model.head_tri_vt.numpy(),
        xy=xy,
        proj=proj,
        landmarks=landmarks,
    )
    # Score the same central support envelope as 85. Pixel observations
    # here are independent of this fit but still synthetic and correlated.
    refs = references(name)
    record = {}
    board = Image.new("RGB", (1200, 780), "#223344")
    draw = ImageDraw.Draw(board)
    board.paste(crop, (36, 60))
    board.paste(Image.fromarray(uv).resize((300, 300)), (0, 420))
    for k, (label, surface) in enumerate(
        [("mean", template), ("identity", v), ("expression", expr)], 1
    ):
        estimate = profile(surface, f)
        record[label] = [
            round(float(np.mean(abs(estimate - other))), 3) for other, _ in refs
        ]
        draw.text(
            (k * 300 + 8, 8), label + " " + str(record[label]) + " mm", font_size=14
        )
        for i, angle in enumerate([(31, -7, -0.85), (-69, 8, 0.93)]):
            board.paste(render(surface, f, *angle), (k * 300, 38 + i * 370))
    board.save(folder / "param.jpg", quality=95)
    record["seconds"] = round(time.monotonic() - start, 3)
    record["input"] = sha(path)
    record["masked"] = sha(folder / "masked.png")
    record["fivePointMm"] = round(
        float(
            np.mean(
                np.linalg.norm(
                    extract_lm5_from_lm68(proj[landmarks]) - points5(p), axis=1
                )
            )
            * 62.5
            / (p[473, 0] - p[468, 0])
        ),
        3,
    )
    (folder / "metrics.json").write_text(json.dumps(record, indent=2))
    print(
        name,
        record["identity"],
        record["mean"],
        record["fivePointMm"],
        record["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    sys.path[:0] = [
        str(SOURCE / "longcat_image/preprocess"),
        str(ROOT / "pipeline"),
        str(ROOT / "proof/85-shape"),
    ]
    model, net = dependency()
    for name in sys.argv[1:]:
        if name not in "mara ivar orla arun ren sanaa lev".split():
            raise ValueError(name)
        run(name, model, net)
