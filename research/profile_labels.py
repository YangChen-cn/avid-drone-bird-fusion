"""Summarise native target sizes. Preserve any existing human review sheet."""
from pathlib import Path
import csv,collections,statistics,math
base=Path(__file__).resolve().parent
groups=collections.defaultdict(list)
videos=collections.defaultdict(list)
for split in ['train','val']:
    for r in csv.DictReader((base/f'{split}_objects.csv').open()):
        s=math.sqrt(float(r['width'])*320*float(r['height'])*256)
        k='bird' if r['class_id']=='0' else 'drone'
        groups[(split,k)].append(s)
        videos[(split,r['video'],k)].append(r['frame'])
with (base/'size_summary.csv').open('w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['split','class','n','median_px','lt8','8_to_lt16','ge16'])
    for (split,k),a in sorted(groups.items()):
        w.writerow([split,k,len(a),round(statistics.median(a),3),sum(x<8 for x in a),sum(8<=x<16 for x in a),sum(x>=16 for x in a)])
review=base/'scene_review.csv'
if not review.exists():
    with review.open('x',newline='') as out:
        w=csv.writer(out)
        w.writerow('split video class frames boxes daylight night fog backlight evidence confidence reviewer notes'.split())
        for key,frames in sorted(videos.items()):w.writerow([*key,len(set(frames)),len(frames),*['unknown']*4,'','','',''])
