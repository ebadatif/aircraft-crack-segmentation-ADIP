import sys, glob, importlib.util, csv, json, re, shutil, datetime as D
import cv2, numpy as np
R=list(csv.DictReader(open('raw/crack_boxes.csv')))
A={};S={};L={}
for f in sorted(glob.glob('anno/a*.py')):
    sp=importlib.util.spec_from_file_location('m',f); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    A.update(m.A); S.update(getattr(m,'SKIP',{})); L.update(getattr(m,'LOWCONF',{}))

# burst ids from original timestamps (photos <=20 s apart = same crack)
pat=re.compile(r'IMG_(\d{8})_(\d{6})')
ts={}
for r in R:
    m=pat.search(r['original_file']); ts[r['file']]=D.datetime.strptime(m[1]+m[2],'%Y%m%d%H%M%S')
order=sorted(set(ts),key=lambda f:ts[f]); burst={}; b=-1; prev=None
for f in order:
    if prev is None or (ts[f]-ts[prev]).total_seconds()>20: b+=1
    burst[f]=b; prev=f

O='out/aircraft_crack_gt_v1'; shutil.rmtree(O,ignore_errors=True)
for d in ('images','masks','annotations','labelme','preview'): __import__('os').makedirs(f'{O}/{d}',exist_ok=True)
files=sorted(set(R[k]['file'] for k in A)); rows=[]; previews=[]
for f in files:
    ks=[k for k,r in enumerate(R) if r['file']==f]
    M=np.zeros((3000,3000),np.uint8); shapes=[]
    for k in ks:
        if k not in A: continue
        for s in A[k]:
            pts=np.array(s[1],np.int32)
            if s[0]=='P': cv2.fillPoly(M,[pts],255); shapes.append({'type':'polygon','points':s[1],'box':k})
            else: cv2.polylines(M,[pts],False,255,int(s[2])); shapes.append({'type':'polyline','points':s[1],'width_px':s[2],'box':k})
    stem=f[:-4]; r0=R[ks[0]]
    shutil.copy('raw/images/'+f,f'{O}/images/{f}')
    cv2.imwrite(f'{O}/masks/{stem}.png',M)
    json.dump({'image':f,'original_file':r0['original_file'],'split':r0['split'],'burst':burst[f],'width':3000,'height':3000,
               'shapes':shapes,'skipped_boxes':{str(k):S[k] for k in ks if k in S},
               'low_confidence':{str(k):L[k] for k in ks if k in L}},open(f'{O}/annotations/{stem}.json','w'),indent=1)
    # LabelMe polygons of the final mask so the team can drag vertices in labelme/CVAT
    cn,_=cv2.findContours(M,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    lm=[{'label':'crack','points':c.reshape(-1,2).tolist(),'group_id':None,'shape_type':'polygon','flags':{}} for c in cn if len(c)>=3]
    json.dump({'version':'5.4.1','flags':{},'shapes':lm,'imagePath':'../images/'+f,'imageData':None,'imageHeight':3000,'imageWidth':3000},
              open(f'{O}/labelme/{stem}.json','w'))
    lc=any(k in L for k in ks); sk=[k for k in ks if k in S]
    rows.append([f,r0['original_file'],r0['split'],burst[f],len([k for k in ks if k in A]),len(sk),int((M>0).sum()),
                 'yes' if lc else 'no','; '.join(L[k] for k in ks if k in L)])
    im=cv2.imread('raw/images/'+f); ov=im.copy(); ov[M>0]=(0,0,255); ov=cv2.addWeighted(im,0.5,ov,0.5,0)
    t=[cv2.resize(x,(300,300),interpolation=cv2.INTER_AREA) for x in (im,cv2.cvtColor(cv2.dilate(M,np.ones((9,9),np.uint8)),cv2.COLOR_GRAY2BGR),ov)]
    p=np.hstack(t); cv2.putText(p,stem+(' *' if lc else ''),(5,22),0,0.6,(0,0,0),4); cv2.putText(p,stem+(' *' if lc else ''),(5,22),0,0.6,(0,255,255),2)
    previews.append(p)
with open(f'{O}/index.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['file','original_file','split','burst','boxes_traced','boxes_skipped','crack_pixels','low_confidence','note']); w.writerows(rows)
with open(f'{O}/skipped_boxes.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['file','original_file','split','box','x1','y1','x2','y2','reason'])
    for k,why in sorted(S.items()):
        r=R[k]; w.writerow([r['file'],r['original_file'],r['split'],r['box'],r['x1'],r['y1'],r['x2'],r['y2'],why])
blank=np.zeros_like(previews[0])
for s in range(0,len(previews),16):
    g=previews[s:s+16]; g+= [blank]*((2-len(g)%2)%2)
    cv2.imwrite(f'{O}/preview/sheet_{s//16:02d}.jpg',np.vstack([np.hstack(g[i:i+2]) for i in range(0,len(g),2)]),[cv2.IMWRITE_JPEG_QUALITY,82])
dropped=sorted(set(r['file'] for r in R)-set(files))
print('images',len(files),'dropped',len(dropped),dropped,'bursts with masks',len(set(burst[f] for f in files)),'lowconf images',sum(r[7]=='yes' for r in rows))
import collections; print(collections.Counter(r[2] for r in rows))
