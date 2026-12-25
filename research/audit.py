"""Run from any directory. Python 3.10+ and Pillow. Does not train or modify data."""
from pathlib import Path
import json,csv,sys,hashlib,collections,subprocess
base=Path(__file__).resolve().parent
root=base.parent/'data/AVID'
full='--metadata-only' not in sys.argv
if full: from PIL import Image
groups={}
seen={}
counts={}
hashes=collections.defaultdict(list)
for split in ['train','val']:
    c=collections.Counter()
    groups[split]=set()
    with (base/f'{split}_objects.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow('split video frame box class_id xc yc width height rgb ir'.split())
        for line in (root/f'metadata/pairs_{split}.jsonl').open():
            m=json.loads(line)
            v=m['video_id']
            groups[split].add(v)
            stem=f"{split}/{v}/{m['frame_idx']:06d}"
            assert stem not in seen and split==m['split']
            seen[stem]=1
            paths=[f'images/{mode}/{stem}.jpg' for mode in ('rgb','ir')]
            if full:
                for path in paths:
                    p=root/path
                    h=hashlib.sha256(p.read_bytes()).hexdigest()
                    hashes[h].append(path)
                    with Image.open(p) as im:
                        im.load()
                        assert im.size==(320,256) and im.format=='JPEG'
                        c['JPEG_'+im.mode]+=1
            rows=(root/f'labels/{stem}.txt').read_text().strip().splitlines()
            c['frames']+=1
            c['empty' if not rows else 'single' if len(rows)==1 else 'multi']+=1
            classes=set()
            for j,row in enumerate(rows):
                k,x,y,a,b=map(float,row.split())
                assert k in (0,1)
                classes.add(int(k))
                c[['bird','drone'][int(k)]]+=1
                if not (0<=x<=1 and 0<=y<=1 and 0<a<=1 and 0<b<=1):c['invalid']+=1
                if min(x-a/2,y-b/2,1-x-a/2,1-y-b/2)<-1e-6:c['edge']+=1
                w.writerow([split,v,m['frame_idx'],j,int(k),x,y,a,b,*paths])
            if len(classes)>1:c['mixed']+=1
            if set(m['classes_present'])!={['bird','drone'][k] for k in classes}:c['class_mismatch']+=1
    c['videos']=len(groups[split])
    counts[split]=dict(c)
    print(split,c)
assert not groups['train']&groups['val']
if full:
    counts['cross_split_duplicate_hashes']=sum(len({p.split('/')[2] for p in l})>1 for l in hashes.values())
    counts['unique_jpegs']=len(hashes)
    with (base/'images.sha256').open('w') as f:
        for h,l in hashes.items():
            for path in l:f.write(f'{h}  {path}\n')
    (base/'audit.json').write_text(json.dumps(counts,indent=2))
    print(counts)
