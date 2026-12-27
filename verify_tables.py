"""Check all six LaTeX tables and document controls against the local CSV files. No network or model required."""
import csv, re, statistics
from pathlib import Path
from audit import load, methods, ok
here = Path(__file__).resolve().parent


def check_documents(baseline):
    """Test the document controls and return the three rows of table IV."""
    pages = range(30, 42)
    with (here / "results/document_controls.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    controls = {(int(r["scene"]), r["method"], int(r["sigma"]), r["variant"]): r
                for r in records}
    designs = [(0, "main"), (0, "nearest"), (3, "main"), (3, "mutual")]
    assert len(controls) == len(records)
    assert set(controls) == {(i, m, s, v) for i in pages for m in methods for s, v in designs}
    for (i, m, s, variant), r in controls.items():
        assert 0 <= int(r["inlier_targets"]) <= int(r["inliers"]) <= int(r["matches"])
        assert int(r["success"]) == ok(r, 3)
        if variant == "main":
            for key in ("matches", "inliers", "error_px", "success"):
                assert r[key] == baseline[i, s, m][key]
        if variant == "mutual":
            original = controls[i, m, s, "main"]
            assert int(r["matches"]) <= int(original["matches"])
            assert int(r["inlier_targets"]) == int(r["inliers"])
            assert 0 <= int(r["main_inliers_kept"]) <= int(original["inlier_targets"])
        else:
            assert not r["main_inliers_kept"]

    table = []
    for m in methods:
        medians = []
        for variant in ("main", "nearest"):
            group = [controls[i, m, 0, variant] for i in pages]
            assert all(ok(r, 3) for r in group)
            medians.append(statistics.median(float(r["error_px"]) for r in group))
        gain = 100 * (1 - medians[0] / medians[1])
        assert round(gain) == {"ORB": 26, "SIFT": 57, "SuperPoint": 23}[m]
        row = [m]
        successes = []
        for variant in ("main", "mutual"):
            group = [controls[i, m, 3, variant] for i in pages]
            successes.append({int(r["scene"]) for r in group if ok(r, 3)})
            row.extend([sum(int(r["matches"]) for r in group), len(successes[-1])])
        excluded = 100 * (1 - row[3] / row[1])
        assert round(excluded) == {"ORB": 24, "SIFT": 55, "SuperPoint": 23}[m]
        if m == "ORB":
            assert successes[0] < successes[1] and len(successes[1] - successes[0]) == 4
        if m == "SIFT":
            assert successes[0] == {40} and successes[1] == {30}
        table.append(row)
        print(m, "median reduction %.2f%%, pairs removed %.2f%%" % (gain, excluded))
    example = controls[32, "SIFT", 3, "main"]
    assert (example["inliers"], example["inlier_targets"]) == ("13", "1")
    filtered = controls[32, "SIFT", 3, "mutual"]
    assert (example["matches"], filtered["matches"], filtered["main_inliers_kept"]) == ("36", "19", "1")
    assert round(100 * (1 - float(filtered["error_px"]) / float(example["error_px"]))) == 97
    assert not ok(filtered, 3)

    with (here / "results/row_transfer.csv").open(encoding="utf-8", newline="") as f:
        transfers = list(csv.DictReader(f))
    counts = {30: 5, 31: 7, 32: 4, 33: 1, 34: 9, 35: 10, 36: 3, 37: 10, 40: 6}
    keys = {(int(r["scene"]), int(r["row"]), r["method"]) for r in transfers}
    assert len(keys) == len(transfers) == 165
    assert keys == {(i, j+1, m) for i, count in counts.items() for j in range(count) for m in methods}
    bounds = {}
    for r in transfers:
        i, j, m = int(r["scene"]), int(r["row"]), r["method"]
        box = tuple(float(r[k]) for k in ("left", "right", "top", "bottom"))
        assert bounds.setdefault((i, j), box) == box
        x0, x1, y0, y1 = box
        assert r["sigma"] == "3" and y1 - y0 == float(r["height"])
        assert bool(r["dx"]) == bool(r["dy"]) == bool(baseline[i, 3, m]["error_px"])
        inside = bool(r["dy"]) and 2*abs(float(r["dx"])) < x1-x0 and 2*abs(float(r["dy"])) < y1-y0
        assert int(r["inside"]) == int(inside)
    orb = [r for r in transfers if r["method"] == "ORB"]
    for m, retained in (("ORB", 55), ("SIFT", 8), ("SuperPoint", 45)):
        assert sum(int(r["inside"]) for r in transfers if r["method"] == m) == retained
    heights = [float(r["height"]) for r in orb]
    assert (len(heights), min(heights), max(heights)) == (55, 19.5, 84)
    assert all(int(r["inside"]) for r in orb)
    assert round(max(abs(float(r["dy"])) for r in orb), 2) == 3.02
    assert sum(not ok(baseline[i, 3, "ORB"], 3) for i in counts) == 2
    print("Document controls, figure 5 and 55 complete rows verified")
    return table


def verify():
    d = load("results/results.csv", range(42), lambda n: "pages" if n >= 30 else "shapes")
    c = load("results/control.csv", range(12), lambda n: "paired_shapes")
    assert all(int(c[i,s,m]["page_scene"]) == 30+i for i,s,m in c)
    with (here/"results/diagnostics.csv").open(encoding="utf-8", newline="") as f:
        z = list(csv.DictReader(f))
    assert len(z) == len(d)
    for r,b in zip(z,d.values()):
        assert all(r[k] == v for k,v in b.items())
        if not r["error_px"]:
            assert r["src_unique"] == r["dst_unique"] == r["flag"] == ""
            continue
        a,g = int(r["src_unique"]),int(r["dst_unique"])
        assert 0 <= min(a,g) <= max(a,g) <= int(r["inliers"])
        assert int(r["flag"]) == int(min(a,g) < 4)
    tex = (here/"article.tex").read_text(encoding="utf-8")
    blocks = re.findall(r"\\begin\{tabular\}[^\n]*\n(.*?)\\end\{tabular\}", tex, re.S)
    assert len(blocks) == 6
    def cells(k):
        block = blocks[k].split(r"\midrule",1)[1]
        return [[c.strip().replace(r"\spoint{}", "SuperPoint").replace(r"\,", "") for c in l.strip()[:-2].split("&")]
                for l in block.splitlines() if "&" in l and l.strip().endswith("\\\\")]
    def check(k,expected):
        assert cells(k) == [[str(x) for x in row] for row in expected], (k+1, cells(k), expected)
        print("Table", k+1, "OK", len(expected), "data rows")
    a,b = range(30), range(30,42)
    expected = []
    for group,ns in [("Фигуры",a),("Документы",b)]:
        for s in range(5):
            expected.append([group if not s else "",len(ns),s]+[sum(ok(d[i,s,m],3) for i in ns) for m in methods])
    check(0,expected)
    expected = []
    for group,ns,s in [("Фигуры",a,4),("Документы",b,3),("Документы",b,4)]:
        for j,m in enumerate(methods):
            es = [float(d[i,s,m]["error_px"]) for i in ns if d[i,s,m]["error_px"]]
            expected.append([group if not j else "",s if not j else "",m,f"{len(es)}/{len(ns)}",f"{statistics.median(es):.3f}".replace(".",",")])
    check(1,expected)
    expected = []
    for m in methods:
        pairs = [(ok(c[i,3,m],3),ok(d[30+i,3,m],3)) for i in range(12)]
        expected.append([m]+[pairs.count(p) for p in [(1,1),(1,0),(0,1),(0,0)]])
    check(2,expected)
    check(3,check_documents(d))
    expected = []
    for m in (*methods,"Всего"):
        subset = [r for r in z if m == "Всего" or r["method"] == m]
        valid = [r for r in subset if r["error_px"]]
        expected.append([m,len(subset),len(valid),sum(1-ok(r,3) for r in valid),sum(int(r["flag"]) for r in valid)])
    check(4,expected)
    assert not any(r["flag"] == "1" and ok(r,3) for r in valid)
    expected=[]
    for name,test in [("Менее 4 пар",lambda r:int(r["inliers"])<4),
                      ("Менее 4 разных точек",lambda r:r["flag"]=="1"),
                      ("Менее 10 пар",lambda r:int(r["inliers"])<10)]:
        expected.append([name]+[sum(test(r) for r in valid if ok(r,3)==v) for v in (0,1)])
    check(5,expected)
    diff = [float(d[i,4,"ORB"]["error_px"])-float(d[i,4,"SIFT"]["error_px"]) for i in a]
    assert min(diff)>0 and round(statistics.median(diff),3)==2.643
    # Section IV.F uses all 30 scenes as the denominator, including ties.
    gap = {i: int(d[i,4,"ORB"]["inliers"]) - int(d[i,4,"SIFT"]["inliers"]) for i in a}
    orb_more = sum(v > 0 for v in gap.values())
    sift_more = sum(v < 0 for v in gap.values())
    ties = {i: int(d[i,4,"ORB"]["inliers"]) for i,v in gap.items() if v == 0}
    assert (orb_more, sift_more, len(ties)) == (21, 7, 2)
    assert ties == {15: 35, 20: 24}
    assert 100 * orb_more == 70 * len(gap)
    print(f"Shapes, sigma=4: ORB more {orb_more}/{len(gap)}, SIFT more {sift_more}, ties {ties}")
    assert len({i for i in b for m in methods if not ok(d[i,2,m],3)})==3
    for report in range(4):
        scores = [sum(ok(d[i,3,m],3) for i in b if (i-30)//3!=report) for m in methods]
        assert scores[0] > max(scores[1:])
    for t in [1,2,3,5]:
        shape = [sum(ok(d[i,4,m],t) for i in a) for m in methods]
        page = [sum(ok(d[i,3,m],t) for i in b) for m in methods]
        assert shape[1] > max(shape[0], shape[2])
        assert (page[0]>max(page[1:])) if t>1 else sum(page)==0
    print("Paired errors, inliers, leave-one-report-out and tolerances OK")
if __name__ == "__main__":
    verify()
