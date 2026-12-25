"""Validate exported pairs, corner geometry, checksums and CSV joins offline."""
import csv
import json
from math import isclose
from pathlib import Path
from hashlib import sha256
import struct
import sys

root = Path(__file__).resolve().parent
dataset = root/"dataset"

def index(path, *columns):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {tuple(int(r[k]) if k!="method" else r[k] for k in columns): r for r in rows}
    assert len(data)==len(rows), f"Duplicate key in {path}"
    return data

def check_image(name, width, height, digest):
    raw = (dataset/name).read_bytes()
    assert raw[:8]==b"\x89PNG\r\n\x1a\n", name
    assert struct.unpack(">II",raw[16:24])==(width,height), name
    assert sha256(raw).hexdigest()==digest, name

def verify():
    crops=json.loads((dataset/"pages/sha256.json").read_text(encoding="utf-8"))
    assert set(crops)=={f"p{i:02d}.png" for i in range(1,13)}
    for name,digest in crops.items():
        check_image("pages/"+name,720,540,digest)
    images=index(dataset/"scenes.csv","scene")
    truth=index(dataset/"homographies.csv","transform")
    assert set(truth)==set(images)=={(i,) for i in range(42)}
    for (i,),r in images.items():
        assert r["source"]==f"source/s{i:02d}.png"
        assert r["dataset"]==("shapes" if i<30 else "pages") and int(r["seed"])==20261213+i
        if i>=30:
            assert (int(r["report"]),int(r["page"]))==((i-30)//3+1,(i-30)%3+2)
            assert r["crop"]==f"pages/p{i-29:02d}.png"
        else:
            assert r["crop"]==r["report"]==r["page"]==""
        check_image(r["source"],640,480,r["sha256"])
        h=truth[i,]
        H=[[float(h[f"h{j}{k}"]) for k in range(3)] for j in range(3)]
        for corner,(x,y) in enumerate([(0,0),(639,0),(639,479),(0,479)]):
            a,b,c=(row[0]*x+row[1]*y+row[2] for row in H)
            u,v=int(h[f"x{corner}"]),int(h[f"y{corner}"])
            assert isclose(a/c,u,abs_tol=1e-6) and isclose(b/c,v,abs_tol=1e-6),i
            assert 8<=abs(x-u)<=88 and 8<=abs(y-v)<=88,i
    for ctl in (False,True):
        path,measure,n,folder=(("control_pairs.csv","control.csv",12,"control") if ctl
                               else ("pairs.csv","results.csv",42,"target"))
        pairs=index(dataset/path,"scene","sigma")
        scores=index(root/"results"/measure,"scene","sigma","method")
        assert set(pairs)=={(i,s) for i in range(n) for s in range(5)}
        assert set(scores)=={(i,s,m) for i,s in pairs for m in ["ORB","SIFT","SuperPoint"]}
        for (i,s),p in pairs.items():
            assert p["source"]==images[i,]["source"]
            assert p["target"]==f"{folder}/s{i:02d}_b{s}.png"
            assert int(p["transform"])==(30+i if ctl else i)
            check_image(p["target"],640,480,p["sha256"])
            if ctl:
                for m in ("ORB","SIFT","SuperPoint"):
                    assert scores[i,s,m]["page_scene"]==p["transform"]
        print(path,len(pairs),"pairs,",len(scores),"method outputs")
    print("OK: 12 crops, 42 sources, 270 targets and 42 ground truth matrices")

if __name__=="__main__":
    if not __debug__:
        sys.exit("Run Python without -O to enable validation.")
    verify()
