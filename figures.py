"""Create figures from the very same images and matches as in the CSV."""
from pathlib import Path
import os, math
import cv2 as cv
import numpy as np
import pymupdf as pdf
import experiment as ex
from audit import load
root=Path(__file__).resolve().parent
data=load('results/results.csv',range(42),lambda n:'pages' if n>=30 else 'shapes')
cv.ocl.setUseOpenCL(False)
cv.setNumThreads(1)
def matches(n,s,name):
    src,target,H=ex.make_scene(n)
    img=cv.GaussianBlur(target,(0,0),s) if s else target
    det=cv.ORB_create(nfeatures=1000) if name=='ORB' else cv.SIFT_create(nfeatures=1000)
    matcher=cv.BFMatcher(cv.NORM_HAMMING if name=='ORB' else cv.NORM_L2)
    p,d=det.detectAndCompute(src,None)
    cv.setRNGSeed(20261213+n)
    k,u=det.detectAndCompute(img,None)
    pairs=[a for a,b in matcher.knnMatch(d,u,k=2) if a.distance<.75*b.distance]
    a=np.float32([p[m.queryIdx].pt for m in pairs]);b=np.float32([k[m.trainIdx].pt for m in pairs])
    M,mask=cv.findHomography(a,b,cv.RANSAC,3.,maxIters=2000,confidence=.995)
    valid=mask.ravel().astype(bool)
    e=float(np.linalg.norm(cv.perspectiveTransform(ex.GRID,M)-cv.perspectiveTransform(ex.GRID,H),axis=2).mean())
    r=data[n,s,name]
    assert len(pairs)==int(r['matches']) and valid.sum()==int(r['inliers']) and abs(e-float(r['error_px']))<1e-5
    return src,img,H,M,a[valid],b[valid],e

INK=(0.075,0.14,0.2); TEAL=(0,0.45,0.42);ORANGE=(0.79,0.25,0.055);BLUE=(0.12,0.29,0.66)
GREY=(.30,.35,.40);GRID=(.79,.82,.85);WHITE=(1,1,1)
# All coordinates are vector units. Fonts are subset before saving.
fonts=Path(os.environ.get('WINDIR',''))/'Fonts'
reg=os.environ.get('FIG_REG',str(fonts/'arial.ttf'))
bold=os.environ.get('FIG_BOLD',str(fonts/'arialbd.ttf'))
class Canvas:
 def __init__(self,w,h):
    self.d=pdf.open();self.p=self.d.new_page(width=w,height=h)
    self.font=[pdf.Font(fontfile=f) for f in (reg,bold)]
    for i,f in enumerate((reg,bold)):self.p.insert_font(fontname='Fnt'+str(i),fontfile=f)
 def text(self,x,y,s,size=13,b=0,c=INK,align=0):
    l=self.font[b].text_length(s,fontsize=size)
    assert x-l*align>=-.6 and x+l*(1-align)<self.p.rect.width+.6,(s,x,l)
    self.p.insert_text((x-l*align,y),s,fontname='Fnt'+str(b),fontsize=size,color=c)
 def line(self,a,b,c=GREY,w=1,dash=None):
    self.p.draw_line(a,b,width=w,color=c,dashes=dash)
 def raster(self,x,y,w,h,a):
    self.p.insert_image(pdf.Rect(x,y,x+w,y+h),stream=cv.imencode('.png',a)[1].tobytes())
 def frame(self,x,y,w,h):
    self.p.draw_rect((x,y,x+w,y+h),color=GRID,width=.65)
 def save(self,n):
    self.d.subset_fonts()
    self.d.save(str(root/'figures'/(n+'.pdf')),garbage=4,deflate=True)
def source():
    t=Canvas(492,457)
    for j,title in enumerate(['Исходный кадр','После преобразования, σ = 3']):
        t.text(2+250*j,16,title,14,1)
    for i,(n,label) in enumerate([(2,'Сцена с фигурами'),(32,'Фрагмент документа')]):
        a,b,H=ex.make_scene(n); b=cv.GaussianBlur(b,(0,0),3)
        y=25+214*i
        for j,img in enumerate([a,b]):
            x=1+250*j
            t.raster(x,y,240,180,img);t.frame(x,y,240,180)
        t.text(1,y+17+180,('а   ' if not i else 'б   ')+label,14,0,GREY)
    t.save('pairs')
def compare(sigma,name):
    t=Canvas(492,487)
    for i,method in enumerate(['ORB','SIFT']):
        a,b,H,M,f,g,e=matches(32,sigma,method);y=29+i*244
        t.text(2,y-10,method+'    σ = '+str(sigma)+' пикс.',16,1)
        t.text(490,y-10,('Ошибка %.2f пикс.'%e).replace('.',',',1),14,1,INK,1)
        for j,im in enumerate((a,b)):
            x=1+250*j
            t.raster(x,y,240,180,im);t.frame(x,y,240,180)
        def xy(pt,side=1):return (1+250*side+(float(pt[0])+.5)*.375,y+(float(pt[1])+.5)*.375)
        # Uniform thinning in RANSAC output order, no manual choice of nearest points.
        take=np.rint(np.linspace(0,len(f)-1,min(13,len(f)))).astype(int)
        for k in take:
            l,r=xy(f[k],0),xy(g[k])
            t.line(l,r,WHITE,1.75)
            t.line(l,r,BLUE,.9)
        for k in take:
            for q in (xy(f[k],0),xy(g[k])):t.p.draw_circle(q,2.3,color=WHITE,fill=BLUE,width=.6)
        for j,hh in enumerate((H,M)):
            pp=cv.perspectiveTransform(ex.SRC[None],hh)[0]
            corners=[xy(pt) for pt in pp]
            if np.ptp(pp[:,0])<2 and np.ptp(pp[:,1])<2:
                t.p.draw_circle(corners[0],7.5,color=ORANGE,width=2.9)
            else:
                t.p.draw_polyline(corners,color=ORANGE if j else TEAL,width=2 if j else 4,closePath=True,dashes='[6 5] 0' if j else None)
        u=len(np.unique(g,axis=0))
        t.text(2,y+199,f'Согласованных пар: {len(f)}. Разных точек справа: {u}.',14,0,GREY)
        print(method,'matches shown',len(take),'inliers',len(f),'distinct',u,'error',e)
    t.line((1,237),(491,237),GRID,1)
    t.save(name)
def mark(t,a,i,col):
    x,y=a
    if i==0:t.p.draw_circle(a,4.3,color=col,fill=WHITE,width=2.2)
    if i==1:t.p.draw_rect((x-4,y-4,x+4,y+4),color=col,width=1.3,fill=col)
    if i==2:t.p.draw_polyline([(x,y-5),(x-5,y+4),(x+5,y+4)],closePath=True,color=col,fill=WHITE,width=2.2)
def key(t,y=14):
    for i,(name,c,x) in enumerate([('ORB',BLUE,66),('SIFT',ORANGE,198),('SuperPoint',TEAL,327)]):
        t.line((x-16,y),(x+16,y),c,2.4)
        mark(t,(x,y),i,c)
        t.text(x+26,y+5,name,15,1,c)
def curve():
    t=Canvas(492,310);key(t)
    for k,(title,seq,sigma) in enumerate([('Фигуры',range(30),4),('Документы',range(30,42),3)]):
        x=42+k*245;Y=256;w=184;h=168
        t.text(x+92,48,title,15,1,INK,.5)
        t.text(x+92,67,'σ = '+str(sigma)+' пикс.',14,0,GREY,.5)
        for v in [0,25,50,75,100]:
            y=Y-h*v/100
            t.line((x,y),(x+w,y),GRID,1)
            t.text(x-7,y+4,str(v).replace('.',','),13,0,GREY,1)
        for a in range(0,11,2):
            t.text(x+a*w/10,Y+20,str(a),13,0,GREY,.5)
        t.line((x,Y),(x,Y-h),GREY,1)
        t.line((x,Y),(x+w,Y),GREY,1)
        t.line((x+w*.3,Y),(x+w*.3,Y-h),GREY,1.4,'[3 3] 0')
        for i,(m,c) in enumerate([('ORB',BLUE),('SIFT',ORANGE),('SuperPoint',TEAL)]):
            errors=sorted([float(data[n,sigma,m]['error_px']) for n in seq if data[n,sigma,m]['error_px'] and float(data[n,sigma,m]['error_px'])<=10])
            last=(x,Y)
            pts=[last]
            for j,e in enumerate(errors):
                xx=x+w*e/10
                pts.extend([(xx,pts[-1][1]),(xx,Y-h*(j+1)/len(seq))])
            pts.append((x+w,pts[-1][1]))
            t.p.draw_polyline(pts,color=c,width=2.4)
            mark(t,(x+.3*w,Y-h*sum(e<=3 for e in errors)/len(seq)),i,c)
    t.text(246,303,'Допуск по средней ошибке, пикс.',15,1,INK,.5)
    t.save('threshold')
def scatter():
    t=Canvas(492,296);key(t)
    x,y,w,h=50,45,413,204
    for v in range(0,65,10):
        xx=x+w*v/65;t.line((xx,y),(xx,y+h),GRID,.65)
        t.text(xx,y+h+17,str(v),13,0,GREY,.5)
    t.text(4,36,'Ошибка, пикс.',13,1,INK)
    def height(v):return y+h*(1-math.log10(v/.1)/math.log10(4000))
    for v in [.1,.3,1,3,10,30,100,300]:
        yy=height(v)
        t.line((x,yy),(x+w,yy),GRID,.85)
        t.text(x-9,yy+4,str(v).replace('.',','),13,0,GREY,1)
    t.line((x,y),(x,y+h));t.line((x,y+h),(x+w,y+h))
    t.line((x,height(3)),(x+w,height(3)),GREY,1.3,'[5 4] 0')
    for i,(m,c) in enumerate([('ORB',BLUE),('SIFT',ORANGE),('SuperPoint',TEAL)]):
        for n in range(30):
            r=data[n,4,m];e=float(r['error_px']);count=int(r['inliers'])
            assert 0.1<=e<=400 and count<=65,(e,count)
            mark(t,(x+w*count/65,height(e)),i,c)
    t.text(247,291,'Число согласованных пар',15,1,INK,.5)
    t.save('scatter')
if __name__=='__main__':
    (root/'figures').mkdir(exist_ok=True)
    source()
    compare(0,'clean')
    compare(3,'matches')
    curve()
    scatter()
