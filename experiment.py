"""Гомография при размытии. Сцены 0–29 сгенерированы, 30–41 — страницы отчётов."""
import sys, json, argparse, importlib.util, os
from hashlib import sha256
import torch
from pathlib import Path
import csv, math, statistics as st
import cv2 as cv
import numpy as np

OUT = Path(__file__).resolve().parent
W, H = 640, 480
BLUR = (0, 1, 2, 3, 4)
SCENES = 30
CAP = 1000
SRC = np.float32([[0,0], [W-1,0], [W-1,H-1], [0,H-1]])
GRID = np.float64([(x,y) for y in np.linspace(0,H-1,5)
                        for x in np.linspace(0,W-1,7)]).reshape(-1,1,2)

def make_scene(n):
    """Каждый индекс задаёт свою текстуру и одну гомографию для всех уровней размытия."""
    rng = np.random.default_rng(20261213+n)
    img = rng.integers(110,185,(H,W),dtype=np.uint8)
    for i in range(160):
        x, y = int(rng.integers(15,W-15)), int(rng.integers(15,H-15))
        r = int(rng.integers(3,30))
        color = int(rng.choice([5,30,75,205,245]))
        if i%4 == 0:
            cv.putText(img, f"{i+n}", (x,y), cv.FONT_HERSHEY_SIMPLEX, r/30+.3, color, 2, cv.LINE_AA)
        elif i%4 == 1:
            cv.circle(img,(x,y),r,color,2,cv.LINE_AA)
        elif i%4 == 2:
            cv.rectangle(img,(x-r,y-r//2),(x+r,y+r//2),color,-1,cv.LINE_AA)
        else:
            cv.line(img,(x-r,y-r),(x+r,y+r//2),color,3,cv.LINE_AA)
    if n>=SCENES:
        name=f'p{n-SCENES+1:02d}.png'
        data=(OUT/'dataset/pages'/name).read_bytes()
        expected=json.loads((OUT/'dataset/pages'/'sha256.json').read_text(encoding='utf-8'))[name]
        if sha256(data).hexdigest()!=expected: raise ValueError(name)
        img=cv.resize(cv.imdecode(np.frombuffer(data,dtype=np.uint8),cv.IMREAD_GRAYSCALE),(W,H),interpolation=cv.INTER_AREA)
    # Выпуклый четырёхугольник с углами внутри исходной рамки.
    dst = SRC + np.float32([[1,1],[-1,1],[-1,-1],[1,-1]]) * rng.integers(8,89,(4,2)).astype(np.float32)
    true = cv.getPerspectiveTransform(SRC,dst)
    target = cv.warpPerspective(img,true,(W,H),flags=cv.INTER_LINEAR,borderValue=145)
    return img, target, true

def assess(detector, matcher, kp0, des0, img, true, ratio=0.75):
    kp, des = detector.detectAndCompute(img,None)
    good = []
    if des is not None and des0 is not None and len(des)>=2:
        good = [a for a,b in matcher.knnMatch(des0,des,k=2) if a.distance < ratio*b.distance]
    if len(good)<4:
        return len(kp),len(good),0,None
    a = np.float32([kp0[m.queryIdx].pt for m in good])
    b = np.float32([kp[m.trainIdx].pt for m in good])
    M, mask = cv.findHomography(a,b,cv.RANSAC,3.0,maxIters=2000,confidence=.995)
    if M is None or not np.all(np.isfinite(M)):
        return len(kp),len(good),0,None
    err = np.linalg.norm(cv.perspectiveTransform(GRID,M)-cv.perspectiveTransform(GRID,true),axis=2).mean()
    return len(kp),len(good),int(mask.sum()),float(err) if np.isfinite(err) else None


# Сверка файлов открытой реализации перед загрузкой
REV='1fda796addba9b6f8e79d586a3699700a86b1cea'
FILES={'demo_superpoint.py':'613706ae7e9ce3fbc2cfe042fc3f37d739838cc2e1dc8ddd08f8ec037765df04',
       'superpoint_v1.pth':'52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e'}

class Detector:
    def __init__(self,directory,fetch):
        for name,digest in FILES.items():
            f=directory/name
            if fetch and not f.exists():
                from urllib.request import urlopen
                directory.mkdir(exist_ok=True,parents=True)
                src='https://raw.githubusercontent.com/magicleap/SuperPointPretrainedNetwork/'+REV+'/'+name
                with urlopen(src,timeout=45) as res: data=res.read(8000000)
                if sha256(data).hexdigest()!=digest: raise ValueError(name)
                f.write_bytes(data)
            if not f.exists() or sha256(f.read_bytes()).hexdigest()!=digest:
                raise RuntimeError(f'Проверьте {name} в {directory} или укажите --fetch для загрузки.')
        spec=importlib.util.spec_from_file_location('sp',directory/'demo_superpoint.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.net=module.SuperPointFrontend(str(directory/'superpoint_v1.pth'),4,0.015,0.7,cuda=False)
    @torch.inference_mode()
    def detectAndCompute(self,im,mask):
        pts,desc,_=self.net.run(im.astype(np.float32)/255.0)
        if desc is None or not pts.shape[1]:
            return [],None
        idx=np.argsort(-pts[2],kind='stable')[:CAP]
        kp=[cv.KeyPoint(float(x),float(y),1.) for x,y in pts[:2,idx].T]
        return kp,np.ascontiguousarray(desc[:,idx].T,dtype=np.float32)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=OUT/'vendor')
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--out',type=Path,default=OUT/'results/results.csv')
    opts=p.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(3)
    cv.ocl.setUseOpenCL(False)
    print('OpenCV',cv.__version__,'NumPy',np.__version__,'Torch',torch.__version__)
    sp=Detector(opts.model,opts.fetch)
    rows=[]
    for n in range(SCENES+12):
        src,target,true=make_scene(n)
        for name,detector,norm in [('ORB',cv.ORB_create(nfeatures=CAP),cv.NORM_HAMMING),
                                   ('SIFT',cv.SIFT_create(nfeatures=CAP),cv.NORM_L2),
                                   ('SuperPoint',sp,cv.NORM_L2)]:
            matcher=cv.BFMatcher(norm)
            kp0,des0=detector.detectAndCompute(src,None)
            for s in BLUR:
                cv.setRNGSeed(20261213+n)
                img=cv.GaussianBlur(target,(0,0),s) if s else target
                k,m,i,e=assess(detector,matcher,kp0,des0,img,true)
                rows.append(dict(dataset='shapes' if n<SCENES else 'pages',scene=n,method=name,sigma=s,
                                 features0=len(kp0),features1=k,matches=m,inliers=i,error_px=e,
                                 success=int(e is not None and e<=3)))
        if n%5==0: print('scene',n,flush=True)
    assert len(rows)==(SCENES+12)*len(BLUR)*3
    with opts.out.with_suffix('.tmp').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(opts.out.with_suffix('.tmp'),opts.out)
    for group in ['shapes','pages']:
        for s in BLUR:
            for name in ['ORB','SIFT','SuperPoint']:
                subset=[v for v in rows if (v['dataset'],v['sigma'],v['method'])==(group,s,name)]
                errors=[v['error_px'] for v in subset if v['error_px'] is not None]
                print(group,s,name,'valid',len(errors),'ok',sum(v['success'] for v in subset),
                      'median',round(st.median(errors),3) if errors else '-')
if __name__=='__main__': main()
