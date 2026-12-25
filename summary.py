"""Сводка результатов по каждой группе. Используется только стандартная библиотека Python."""
from pathlib import Path
from statistics import median
import csv, sys, math
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results/results.csv'
with source.open(encoding='utf-8-sig',newline='') as stream:
    rows=list(csv.DictReader(stream))
index={(int(r['scene']),int(r['sigma']),r['method']):r for r in rows}
methods=('ORB','SIFT','SuperPoint')
assert len(index)==len(rows)==630
print('Ошибки в пикселях. Порядок полей: медиана / оценки / успехи.')
for group,scenes in [('shapes',range(30)),('pages',range(30,42))]:
    for s in range(5):
        parts=[]
        for name in methods:
            data=[index[n,s,name] for n in scenes]
            err=[float(r['error_px']) for r in data if r['error_px']]
            for r in data:
                assert r['dataset']==group
                assert 0<=int(r['inliers'])<=int(r['matches'])<=int(r['features0'])
                assert int(r['success'])==int(bool(r['error_px']) and float(r['error_px'])<=3)
                if r['error_px']:
                    assert int(r['matches'])>=4 and math.isfinite(float(r['error_px'])) and float(r['error_px'])>=0
            e=f'{median(err):.3f}'.replace('.',',') if err else '—'
            ok=sum(int(r['success']) for r in data)
            parts.append(f'{name} {e} / {len(err)} / {ok}')
        print(group,s,' | '.join(parts))
pairs=[(index[n,4,'ORB'],index[n,4,'SIFT']) for n in range(30)]
print('Фигуры, σ = 4. Больше согласованных пар у ORB',sum(int(x['inliers'])>int(y['inliers']) for x,y in pairs))
diff=[float(x['error_px'])-float(y['error_px']) for x,y in pairs if x['error_px'] and y['error_px']]
print('В пользу SIFT',sum(e>0 for e in diff),'из',len(diff),'парная медиана',round(median(diff),3))
print('Документы, σ = 3. Медианы числа пар',*[median(int(index[n,3,m]['matches']) for n in range(30,42)) for m in methods])
print('Документы, σ = 4. Меньше 4 пар у SuperPoint',sum(int(index[n,4,'SuperPoint']['matches'])<4 for n in range(30,42)))
