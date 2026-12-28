"""Restore the pinned authorized public code and weights; verify all original hashes; apply local patches."""
import pathlib,urllib.request,json,hashlib,concurrent.futures,shutil
R=pathlib.Path(__file__).parent
src=json.loads((R/'restore-manifest-v6.json').read_text());m=[r for r in src if r['path'].startswith('upstream/') or r['path']=='step-075000.pth']
# Files needed for official restore only; all unrelated historical data omitted.
def get(r):
 p=R/(r['path'].replace('upstream/','worktree/',1) if r['path'].startswith('upstream/') else r['path']);p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  with urllib.request.urlopen(r['url'],timeout=120) as a,open(str(p)+'.partial','wb') as b:shutil.copyfileobj(a,b,1024*1024)
  pathlib.Path(str(p)+'.partial').rename(p)
 with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 assert h==r['sha256'] and p.stat().st_size==r['bytes'],(str(p),h)
 print('verified',r['path'],flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(get,m))
p=R/'worktree/ink-detection/koine_machines/inference/infer.py';(R/'original').mkdir(exist_ok=True);shutil.copyfile(p,R/'original/infer.py');print('original ready; run patch_infer.py')
