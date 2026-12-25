"""Verify all tracked regular files and resolved LFS content against the pinned AVID commit."""
import hashlib,subprocess,re,json
from pathlib import Path
base=Path(__file__).resolve().parent
root=base.parent/'data'/'AVID'
rev='1c265ab53fc190eacafd82af5bec18bb7a05e181'
tree=subprocess.check_output(['git','ls-tree','-r',rev],cwd=root).decode().splitlines()
g=subprocess.Popen(['git','cat-file','--batch'],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
lfs=0
errors=[]
for entry in tree:
    hdr,name=entry.split('\t',1)
    g.stdin.write((hdr.split()[-1]+'\n').encode())
    g.stdin.flush()
    n=int(g.stdout.readline().split()[-1])
    b=g.stdout.read(n)
    assert g.stdout.read(1)==b'\n'
    p=root/name
    if not p.is_file():errors.append(name);continue
    data=p.read_bytes()
    if b.startswith(b'version https://git-lfs.github.com/spec/v1'):
        lfs+=1
        digest=re.search(rb'sha256:([a-f0-9]+)',b)[1].decode()
        if hashlib.sha256(data).hexdigest()!=digest:errors.append(name)
    elif data!=b:errors.append(name)
g.stdin.close()
assert g.wait()==0
result={'revision':rev,'tracked':len(tree),'lfs':lfs,'mismatch_or_missing':len(errors),'examples':errors[:10]}
print(result)
(base/'release_check.json').write_text(json.dumps(result,indent=2))
if errors:raise SystemExit(1)
