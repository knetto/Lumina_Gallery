import io, json, os, random, sys, tarfile, time
from pathlib import Path
sys.path[:0]=['build/eval','tools']
import numpy as np
from PIL import Image
from bench_lfw_identity import align_face, load_pairs, ArcFaceEmbedder
from bench_face_detectors import ScrfdDetector
paths=Path('build/eval/datasets')
glint=json.loads(Path('build/recognition-results/reliability-lfw-vectors.json').read_text())
detector=ScrfdDetector('app/src/main/flagship_assets/face_detection_scrfd_10g.onnx')
model=ArcFaceEmbedder('build/eval/models/adaface_ir_50.onnx')
ada={}
start=time.perf_counter()
with tarfile.open(paths/'lfw.tgz','r:gz') as archive:
    for member in archive:
        if member.name not in glint: continue
        im=Image.open(io.BytesIO(archive.extractfile(member).read())).convert('RGB')
        boxes,scores,points=detector.detect(im,threshold=.40)
        if not len(boxes):continue
        crop=align_face(im,points[int(np.argmax(scores))])
        low=crop.resize((16,16),Image.Resampling.BILINEAR).resize((112,112),Image.Resampling.BILINEAR)
        ada[member.name]=(model.embed(crop,True),model.embed(low,True))
        if len(ada)%50==0:print(len(ada),time.perf_counter()-start,flush=True)
keys=sorted(ada)
print('matched',len(keys),'of',len(glint))
ids=np.array([k.split('/')[1] for k in keys])
i,j=np.triu_indices(len(keys),1)
same=ids[i]==ids[j]
for v in [0,1]:
    def scores(d):
        x=np.array([d[k] for k in keys])
        return (x[:,0]@x[:,v].T)[i,j]
    a,b=scores(glint),scores(ada)
    for name,s in [('Glint',a),('Ada',b),('average',(a+b)/2)]:
        print(v,name,len(s[same]),len(s[~same]),'correct at zero and 0.1% false accepts',[(s[same]>np.quantile(s[~same],q)).sum().item() for q in [1,.999]],'at .5', (s[same]>=.5).sum(),(s[~same]>=.5).sum())
