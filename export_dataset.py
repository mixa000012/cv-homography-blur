"""Recreate local PNGs and ground truth. No downloads or inference."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import cv2 as cv
import numpy as np
import experiment as ex

def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def image(root, name, pixels):
    path = root/name
    path.parent.mkdir(exist_ok=True, parents=True)
    ok, encoded = cv.imencode(".png", pixels, [cv.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise ValueError(name)
    path.write_bytes(encoded.tobytes())
    return sha256(encoded).hexdigest()

def export(root):
    root.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    images = [ex.make_scene(n) for n in range(42)]
    scenes, transforms = [], []
    for n, (src, target, H) in enumerate(images):
        name = f"source/s{n:02d}.png"
        scenes.append(dict(scene=n, dataset="shapes" if n < 30 else "pages",
                           source=name, seed=20261213+n,
                           report=(n-30)//3+1 if n>=30 else "",
                           page=(n-30)%3+2 if n>=30 else "",
                           crop=f"pages/p{n-29:02d}.png" if n>=30 else "",
                           sha256=image(root,name,src)))
        row = dict(transform=n)
        row.update({f"h{i}{j}": float(H[i,j]) for i in range(3) for j in range(3)})
        pts = cv.perspectiveTransform(ex.SRC[None],H)[0]
        for k,(x,y) in enumerate(pts):
            row[f"x{k}"], row[f"y{k}"] = round(float(x)), round(float(y))
        transforms.append(row)
    table(root/"scenes.csv",scenes)
    table(root/"homographies.csv",transforms)
    for control in (False,True):
        rows = []
        folder = "control" if control else "target"
        for i in range(12 if control else 42):
            t = 30+i if control else i
            src, target, _ = images[i]
            if control:
                target = cv.warpPerspective(src,images[t][2],(ex.W,ex.H),
                                            flags=cv.INTER_LINEAR,borderValue=145)
            for sigma in ex.BLUR:
                frame = cv.GaussianBlur(target,(0,0),sigma) if sigma else target
                name = f"{folder}/s{i:02d}_b{sigma}.png"
                rows.append(dict(scene=i, sigma=sigma, transform=t, source=scenes[i]["source"],
                                 target=name, sha256=image(root,name,frame)))
        table(root/("control_pairs.csv" if control else "pairs.csv"),rows)
    print("Created 42 sources, 210 main pairs, 60 control pairs and 42 homographies.")

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=ex.OUT/"dataset")
    export(ap.parse_args().out)
