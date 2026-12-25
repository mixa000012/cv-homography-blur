"""Control: apply each page's known geometry to the first 12 synthetic images."""
from pathlib import Path
import csv, argparse
import experiment as ex
import cv2 as cv
import numpy as np
import torch
here=Path(__file__).resolve().parent
def run(model,out):
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    torch.set_num_threads(3)
    sp=ex.Detector(model,False)
    rows=[]
    for i in range(12):
        src=ex.make_scene(i)[0]
        H=ex.make_scene(i+30)[2]
        target=cv.warpPerspective(src,H,(ex.W,ex.H),flags=cv.INTER_LINEAR,borderValue=145)
        for name,det,norm in [('ORB',cv.ORB_create(nfeatures=ex.CAP),cv.NORM_HAMMING),
                              ('SIFT',cv.SIFT_create(nfeatures=ex.CAP),cv.NORM_L2),('SuperPoint',sp,cv.NORM_L2)]:
            matcher=cv.BFMatcher(norm)
            kp0,des0=det.detectAndCompute(src,None)
            for s in ex.BLUR:
                cv.setRNGSeed(20261213+30+i)
                img=cv.GaussianBlur(target,(0,0),s) if s else target
                k,m,a,e=ex.assess(det,matcher,kp0,des0,img,H)
                rows.append(dict(dataset='paired_shapes',scene=i,page_scene=30+i,method=name,sigma=s,features0=len(kp0),
                                 features1=k,matches=m,inliers=a,error_px=e,success=int(e is not None and e<=3)))
    assert len(rows)==180
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=here/'vendor')
    p.add_argument('--out',type=Path,default=here/'results/control.csv')
    args=p.parse_args()
    run(args.model,args.out)
