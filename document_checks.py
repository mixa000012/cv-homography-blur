"""Парные опыты на 12 фрагментах документов и перенос центров строк таблиц."""
import argparse
import csv
import math
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

import experiment as ex


def table_rows(image):
    """Разметка полных строк, включая заголовки, для этих цифровых страниц."""
    dark = image < 200
    width = image.shape[1]
    horizontal = np.flatnonzero(dark.sum(axis=1) > 0.75 * width)
    runs = np.split(horizontal, np.flatnonzero(np.diff(horizontal) > 1) + 1)
    lines = [float(run.mean()) for run in runs if run.size]
    for top, bottom in zip(lines, lines[1:]):
        # Боковые линии отделяют строки от промежутка между таблицами на фрагменте 37.
        band = dark[math.floor(top) + 2:math.ceil(bottom) - 1]
        side = np.flatnonzero(band.all(axis=0))
        if len(side) >= 2 and side[-1] - side[0] > 0.75 * width:
            yield int(side[0]), int(side[-1]), top, bottom


def fit(k0, k1, pairs, true):
    """Те же параметры подбора матрицы и контрольная сетка, что в основном опыте."""
    if len(pairs) < 4:
        return None, np.zeros(len(pairs), dtype=bool), None
    a = np.float32([k0[m.queryIdx].pt for m in pairs])
    b = np.float32([k1[m.trainIdx].pt for m in pairs])
    matrix, mask = cv.findHomography(a, b, cv.RANSAC, 3.0, maxIters=2000, confidence=0.995)
    if matrix is None or not np.isfinite(matrix).all():
        return None, np.zeros(len(pairs), dtype=bool), None
    delta = cv.perspectiveTransform(ex.GRID, matrix) - cv.perspectiveTransform(ex.GRID, true)
    error = float(np.linalg.norm(delta, axis=2).mean())
    if not math.isfinite(error):
        return None, mask.ravel().astype(bool), None
    return matrix, mask.ravel().astype(bool), error


def check_row(bounds, matrix, true):
    """Координаты и ошибки в системе исходной страницы. Пустые поля при отказе."""
    left, right, top, bottom = bounds
    x, y = (left + right) / 2, (top + bottom) / 2
    row = dict(left=left, right=right, top=top, bottom=bottom, height=bottom-top,
               dx=None, dy=None, inside=0)
    if matrix is None:
        return row
    # Проекция оценкой на кадр 2, затем возвращение по известной геометрии.
    p = np.linalg.solve(true, matrix @ np.array([x, y, 1.0]))
    if np.isfinite(p).all() and abs(p[2]) > 1e-12:
        u, v = p[:2] / p[2]
        row.update(dx=float(u-x), dy=float(v-y),
                   inside=int(left < u < right and top < v < bottom))
    return row


def select(matcher, des0, des1):
    if des0 is None or des1 is None or len(des1) < 2:
        return []
    return [m for m, other in matcher.knnMatch(des0, des1, k=2)
            if m.distance < 0.75 * other.distance]


def measure(scene, method, sigma, variant, true, k0, k1, pairs):
    cv.setRNGSeed(20261213 + scene)
    matrix, mask, error = fit(k0, k1, pairs, true)
    targets = {p.trainIdx for p, keep in zip(pairs, mask) if keep}
    record = dict(scene=scene, method=method, sigma=sigma, variant=variant,
                  matches=len(pairs), inliers=int(mask.sum()), error_px=error,
                  success=int(error is not None and error <= 3),
                  inlier_targets=len(targets), main_inliers_kept=None)
    return matrix, mask, record


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(model, out):
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    torch.set_num_threads(3)
    sp = ex.Detector(model, False)
    with (ex.OUT / "results/results.csv").open(encoding="utf-8") as f:
        main = {(int(r["scene"]), r["method"], int(r["sigma"])): r
                for r in csv.DictReader(f) if r["dataset"] == "pages"}
    controls, transfers = [], []
    for scene in range(ex.SCENES, ex.SCENES + 12):
        src, target, true = ex.make_scene(scene)
        rows = list(table_rows(src))
        nearest = cv.warpPerspective(src, true, (ex.W, ex.H), flags=cv.INTER_NEAREST, borderValue=145)
        blurred = cv.GaussianBlur(target, (0, 0), 3)
        for method, detector, norm in [
            ("ORB", cv.ORB_create(nfeatures=ex.CAP), cv.NORM_HAMMING),
            ("SIFT", cv.SIFT_create(nfeatures=ex.CAP), cv.NORM_L2),
            ("SuperPoint", sp, cv.NORM_L2),
        ]:
            matcher = cv.BFMatcher(norm)
            k0, d0 = detector.detectAndCompute(src, None)
            for sigma, variant, image in [
                (0, "main", target), (0, "nearest", nearest),
                (3, "main", blurred),
            ]:
                cv.setRNGSeed(20261213 + scene)
                k1, d1 = detector.detectAndCompute(image, None)
                pairs = select(matcher, d0, d1)
                matrix, mask, result = measure(scene, method, sigma, variant, true, k0, k1, pairs)
                if variant == "main":
                    ref = main[scene, method, sigma]
                    for key in ("matches", "inliers", "error_px", "success"):
                        value = "" if result[key] is None else str(result[key])
                        if value != ref[key]:
                            raise ValueError((scene, method, sigma, key, value, ref[key]))
                controls.append(result)
                if sigma != 3:
                    continue
                for i, bounds in enumerate(rows, 1):
                    transfers.append(dict(scene=scene, method=method, sigma=sigma, row=i,
                                          **check_row(bounds, matrix, true)))

                # В обратном направлении ищем только ближайшего соседа.
                # Сравниваем с исходной маской до повторной оценки матрицы.
                back = {m.queryIdx: m.trainIdx for m in matcher.match(d1, d0)} if pairs else {}
                mutual = [j for j, m in enumerate(pairs) if back.get(m.trainIdx) == m.queryIdx]
                _, _, checked = measure(scene, method, sigma, "mutual", true, k0, k1,
                                        [pairs[j] for j in mutual])
                checked["main_inliers_kept"] = int(mask[mutual].sum())
                controls.append(checked)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "document_controls.csv", controls)
    write_csv(out / "row_transfer.csv", transfers)
    print("Reproduced 72 baseline estimates. Saved", len(controls), "records and",
          len(transfers), "row checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ex.OUT / "vendor")
    parser.add_argument("--out", type=Path, default=ex.OUT / "results")
    args = parser.parse_args()
    run(args.model, args.out)
