"""Recalculate descriptive tables. No networks, no third-party packages."""
from pathlib import Path
import csv, math, statistics, hashlib, json
here=Path(__file__).resolve().parent
methods=('ORB','SIFT','SuperPoint')
def load(filename, scenes, group):
    with (here/filename).open(encoding='utf-8-sig',newline='') as f:
        records=list(csv.DictReader(f))
    d={(int(r['scene']),int(r['sigma']),r['method']):r for r in records}
    assert len(d)==len(records) and set(d)=={(n,s,m) for n in scenes for s in range(5) for m in methods}
    for (n,s,m),r in d.items():
        assert r['dataset']==group(n)
        assert 0<=int(r['inliers'])<=int(r['matches'])<=int(r['features0'])
        assert r['success'] in ['0','1']
        if r['error_px']:
            e=float(r['error_px'])
            assert math.isfinite(e) and e>=0 and int(r['matches'])>=4
        assert int(r['success'])==ok(r,3)
    return d
def ok(r,t):
    return int(bool(r['error_px']) and float(r['error_px'])<=t)
def stats(rows):
    es=[float(r['error_px']) for r in rows if r['error_px']]
    return [len(rows),len(es),len(rows)-len(es),*(sum(ok(r,t) for r in rows) for t in [1,2,3,5]),round(statistics.median(es),6) if es else '',statistics.median(int(r['matches']) for r in rows),statistics.median(int(r['inliers']) for r in rows)]
def report():
    for p,h in json.loads((here/'dataset/pages/sha256.json').read_text('utf-8')).items():
        assert hashlib.sha256((here/'dataset/pages'/p).read_bytes()).hexdigest()==h
    d=load('results/results.csv',range(42),lambda n:'pages' if n>=30 else 'shapes')
    c=load('results/control.csv',range(12),lambda n:'paired_shapes')
    lines=[['set','sigma_px','method','pairs','matrices','no_matrix','ok_1px','ok_2px','ok_3px','ok_5px','median_error_px_given_matrix','median_matches','median_inliers']]
    for key,src,ids in [('shapes',d,range(30)),('pages',d,range(30,42)),('paired_shapes',c,range(12))]:
        for s in range(5):
            for m in methods:
                lines.append([key,s,m]+stats([src[i,s,m] for i in ids]))
    with (here/'results/statistics.csv').open('w',newline='',encoding='utf-8') as f:csv.writer(f).writerows(lines)
    for line in lines[1:]:
        if line[1] in (3,4):print(*line)
    print('Pages by report (sigma 3): ORB SIFT SuperPoint, out of 3')
    for i in range(30,42,3):
        print(1+(i-30)//3, *[sum(ok(d[j,3,m],3) for j in range(i,i+3)) for m in methods])
    print('Common projections (shapes only, pages only, both, neither)')
    for m in methods:
        for s in (2,3,4):
            v=[(ok(c[i,s,m],3),ok(d[30+i,s,m],3)) for i in range(12)]
            print(m,s,[v.count(x) for x in [(1,0),(0,1),(1,1),(0,0)]])
    print('Shapes, sigma=4, more inliers for ORB and smaller error for SIFT:',
          sum(int(d[i,4,'ORB']['inliers'])>int(d[i,4,'SIFT']['inliers']) and float(d[i,4,'SIFT']['error_px'])<float(d[i,4,'ORB']['error_px']) for i in range(30)))
    for m in methods:
        print(m,'pages s=3, fewer than four pairs / >=4 but no matrix / matrix outside tolerance',
              [sum(predicate(d[i,3,m]) for i in range(30,42)) for predicate in
               (lambda r:int(r['matches'])<4,lambda r:int(r['matches'])>=4 and not r['error_px'],lambda r:bool(r['error_px']) and not ok(r,3))])
    print('630 main and 180 supplementary records verified')
if __name__=='__main__':report()
