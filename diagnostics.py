"""Supplementary audit of coordinate coincidences in the original RANSAC masks."""
from pathlib import Path
import numpy as np, cv2 as cv
import csv, argparse, tempfile, sys
import experiment as ex
here=Path(__file__).resolve().parent
original=cv.findHomography
seen=[]
def trace(a,b,*args,**kwargs):
    M,mask=original(a,b,*args,**kwargs)
    if M is not None and np.all(np.isfinite(M)):
        keep=mask.ravel().astype(bool)
        seen.append((int(keep.sum()),len(np.unique(a[keep],axis=0)),len(np.unique(b[keep],axis=0))))
    return M,mask
def run(model,out):
    cv.findHomography=trace
    seen.clear()
    old=sys.argv
    try:
        with tempfile.TemporaryDirectory() as directory:
            clone=Path(directory)/'actual.csv'
            sys.argv=['experiment.py','--model',str(model),'--out',str(clone)]
            ex.main()
            assert clone.read_bytes()==(here/'results/results.csv').read_bytes(), 'Difference in original CSV: compare versions of libraries before interpreting the masks'
    finally:
        sys.argv=old
        cv.findHomography=original
    rows=list(csv.DictReader((here/'results/results.csv').open(encoding='utf-8')))
    assert len(seen)==sum(bool(r['error_px']) for r in rows)
    idx=iter(seen)
    for r in rows:
        r.update(src_unique='',dst_unique='',flag='')
        if r['error_px']:
            n,k1,k2=next(idx)
            assert int(r['inliers'])==n
            r.update(src_unique=k1,dst_unique=k2,flag=int(min(k1,k2)<4))
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for group in ['shapes','pages']:
        for name in ['ORB','SIFT','SuperPoint']:
            a=[r for r in rows if r['dataset']==group and r['method']==name and r['error_px']]
            print(group,name,'estimated, bad, flagged, false flags:',len(a),sum(r['success']=='0' for r in a),sum(x['flag'] for x in a),sum(x['flag'] and x['success']=='1' for x in a))
    for x in rows:
        if x['flag']:print(*(x[k] for k in ('scene','sigma','method','inliers','src_unique','dst_unique','error_px')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=here/'vendor')
    p.add_argument('--out',type=Path,default=here/'results/diagnostics.csv')
    o=p.parse_args()
    run(o.model,o.out)
