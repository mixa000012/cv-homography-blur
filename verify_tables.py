"""Check all five LaTeX tables against the local CSV files. No network or model required."""
import csv, re, statistics
from pathlib import Path
from audit import load, methods, ok
here = Path(__file__).resolve().parent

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
    assert len(blocks) == 5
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
    expected = []
    for m in (*methods,"Всего"):
        subset = [r for r in z if m == "Всего" or r["method"] == m]
        valid = [r for r in subset if r["error_px"]]
        expected.append([m,len(subset),len(valid),sum(1-ok(r,3) for r in valid),sum(int(r["flag"]) for r in valid)])
    check(3,expected)
    assert not any(r["flag"] == "1" and ok(r,3) for r in valid)
    expected=[]
    for name,test in [("Менее 4 пар",lambda r:int(r["inliers"])<4),
                      ("Менее 4 разных точек",lambda r:r["flag"]=="1"),
                      ("Менее 10 пар",lambda r:int(r["inliers"])<10)]:
        expected.append([name]+[sum(test(r) for r in valid if ok(r,3)==v) for v in (0,1)])
    check(4,expected)
    diff = [float(d[i,4,"ORB"]["error_px"])-float(d[i,4,"SIFT"]["error_px"]) for i in a]
    assert min(diff)>0 and round(statistics.median(diff),3)==2.643
    assert sum(int(d[i,4,"ORB"]["inliers"])>int(d[i,4,"SIFT"]["inliers"]) for i in a)==21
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
