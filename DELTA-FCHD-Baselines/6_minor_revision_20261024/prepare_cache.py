"""Build the original RGB input arrays from a released DELTA directory."""
from pathlib import Path
import argparse,csv,hashlib,json
import cv2,numpy as np
from PIL import Image

PLANES=['Abdomen','4CH','LVOT','RVOT','3VT']
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def build_case(row,dataset,cache):
    def actual(value):
        p=Path(value)
        return dataset.parent/p if p.parts[0]==dataset.name else dataset/p
    images=[];files=[]
    for plane in PLANES:
        p=actual(row[plane+'_path'])
        with Image.open(p) as image:images.append(np.asarray(image.convert('RGB').resize((224,224),Image.Resampling.BILINEAR),dtype=np.uint8))
        files.append(dict(name=p.name,sha256=digest(p)))
    p=actual(row['video_path']);cap=cv2.VideoCapture(str(p));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert total>=32,(row['case_id'],total)
    indices=np.linspace(0,total-1,32,dtype=int);chosen=set(indices.tolist());frames=[];position=0
    while cap.isOpened():
        ok,frame=cap.read()
        if not ok:break
        if position in chosen:
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            frames.append(np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.BILINEAR),dtype=np.uint8))
        position+=1
    cap.release();assert len(frames)==32
    files.append(dict(name=p.name,sha256=digest(p),sampled_indices=indices.tolist(),decoded_frame_count=position))
    target=cache/(row['case_id']+'.npz')
    np.savez_compressed(target,images=np.stack(images),video=np.stack(frames))
    return dict(case_id=row['case_id'],split=row['split'],class_id=int(row['class_id']),label=int(int(row['class_id'])!=0),cache=target.name,cache_sha256=digest(target),source_files=files)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True);parser.add_argument('--cache',type=Path,required=True);args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    with (args.dataset/'metadata.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==752 and len({r['case_id'] for r in rows})==752
    cases=[build_case(row,args.dataset,args.cache) for row in sorted(rows,key=lambda r:r['case_id'])]
    manifest=dict(plane_order=PLANES,cases=cases,preprocessing='RGB; PIL bilinear 224x224; 32 uniformly sampled frames; no augmentation. Model normalizes pixels to [-1,1].')
    (args.cache/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Prepared {len(cases)} paired cases')
if __name__=='__main__':main()
