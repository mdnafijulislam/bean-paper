"""Are the same-object groups software copies or repeat photographs?

For every pair inside the exported groups (notebook 13, copies/<class>/<group>/), SIFT matches on the object are fitted
with a similarity (rotation + scale + shift, what a software copy needs) and with a homography (also perspective).
A software copy fits the similarity to resampling noise and the homography gains nothing; a new photograph of the
same object needs perspective and shows changed lighting. Positive controls: synthetic rotated/flipped/rescaled copies
(JPEG q90). Negative controls: sample photos of different objects of the same class.

    python tools/check_repeat_photos.py <figure_photos dir> data/results/leakfree/repeat_photo_check.csv
"""
import cv2, numpy as np, glob, itertools, io, sys
import pandas as pd
from PIL import Image
base = sys.argv[1] + '/copies'
SAMPLES = sys.argv[1] + '/samples'
OUTCSV = sys.argv[2]
sift=cv2.SIFT_create(nfeatures=4000)
cv2.setRNGSeed(0)
def load(f):
    a=np.asarray(Image.open(f).convert('RGB')); return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
def mask(g): return (g<235).astype(np.uint8)
def feats(g):
    return sift.detectAndCompute(g, mask(g))
bf=cv2.BFMatcher()
def compare(ga,gb):
    best=None
    for flip in (False,True):
        g2=gb[:, ::-1].copy() if flip else gb
        ka,da=feats(ga); kb,db=feats(g2)
        if da is None or db is None or len(kb)<10: continue
        m=[x for x,y in bf.knnMatch(da,db,k=2) if x.distance<0.75*y.distance]
        if len(m)<8: continue
        pa=np.float32([ka[x.queryIdx].pt for x in m]); pb=np.float32([kb[x.trainIdx].pt for x in m])
        S,inl=cv2.estimateAffinePartial2D(pb,pa,method=cv2.RANSAC,ransacReprojThreshold=3.0,maxIters=5000)
        if S is None: continue
        inl=inl.ravel().astype(bool)
        if inl.sum()<6: continue
        res_s=np.linalg.norm((pb[inl]@S[:,:2].T+S[:,2])-pa[inl],axis=1)
        H,_=cv2.findHomography(pb[inl],pa[inl],0)
        ph=cv2.perspectiveTransform(pb[inl][None],H)[0]; res_h=np.linalg.norm(ph-pa[inl],axis=1)
        w=cv2.warpAffine(g2,S,(ga.shape[1],ga.shape[0]),borderValue=255)
        mm=(mask(ga)&mask(w)).astype(bool)
        x=ga[mm].astype(float); y=w[mm].astype(float)
        ncc=float(np.corrcoef(x,y)[0,1]) if mm.sum()>100 else 0
        iou=mm.sum()/max(1,(mask(ga)|mask(w)).sum())
        r=dict(flip=flip,matches=len(m),inliers=int(inl.sum()),inl_frac=float(inl.mean()),res_sim=float(np.median(res_s)),
               res_hom=float(np.median(res_h)),ncc=ncc,iou=float(iou),scale=float(np.hypot(*S[:,0])),
               angle=float(np.degrees(np.arctan2(S[1,0],S[0,0]))))
        if best is None or r['inliers']>best['inliers']: best=r
    return best
out=[]
groups=sorted(glob.glob(base+'/*/*'))
for g in groups:
    fs=sorted(glob.glob(g+'/*.jpg')); ims=[load(f) for f in fs]
    for i,j in itertools.combinations(range(len(fs)),2):
        r=compare(ims[i],ims[j]) or {}
        r.update(group=g.split('copies/')[1],a=i,b=j); out.append(r)
# positive controls: synthetic software copies
for g in groups[:6]:
    f=sorted(glob.glob(g+'/*.jpg'))[0]; im=Image.open(f).convert('RGB')
    for ang,sc,fl in ((23,0.85,False),(90,1.0,True),(-40,1.1,True)):
        t=im.transpose(Image.FLIP_LEFT_RIGHT) if fl else im
        t=t.resize((int(t.width*sc),int(t.height*sc)),Image.LANCZOS).rotate(ang,expand=False,fillcolor='white',resample=Image.BICUBIC)
        t=t.resize(im.size, Image.LANCZOS) if t.size!=im.size else t
        b=io.BytesIO(); t.save(b,'JPEG',quality=90); t=Image.open(b)
        r=compare(load(f),cv2.cvtColor(np.asarray(t.convert('RGB')),cv2.COLOR_RGB2GRAY)) or {}
        r.update(group='CONTROL_software_copy',a=0,b=f'{ang},{sc},{fl}'); out.append(r)
# negative controls: different classes' sample photos of same class (different objects)
for c in ['Bean_No_Disease','Bean_Halo_Blight','Bean_Healthy']:
    fs=sorted(glob.glob(f'{SAMPLES}/{c}/*.jpg'))[:4]; ims=[load(f) for f in fs]
    for i,j in itertools.combinations(range(len(fs)),2):
        r=compare(ims[i],ims[j]) or {}; r.update(group='CONTROL_samples_'+c,a=i,b=j); out.append(r)
d = pd.DataFrame(out)
d['homography_gain'] = d.res_hom / d.res_sim
d.round(4).to_csv(OUTCSV, index=False)
