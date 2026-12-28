"""Resumes after host detached during 3rd trial, never overwriting completed outputs.
Order of primary remaining control preserved; secondary prefetch interleaved as specified.
"""
import json,time,sys
from pathlib import Path
import benchmark_remote as base
import benchmark_prefetch as pf
import torch,numpy as np
from vesuvius.image_proc.intensity.normalization import normalize_robust
r=Path('remote-runs.json')
records=json.loads(r.read_text())
assert len(records)>=2
assert records[0]['mode']=='split_local' and records[1]['mode']=='fused'
q=Path('remote-prefetch-runs.json');pr=json.loads(q.read_text()) if q.exists() else []
cfg,device=base.setup()
data=np.load('reference-prepared.npy',mmap_mode='r')
t=torch.from_numpy(normalize_robust(np.asarray(data[2:19,:128,:128]).copy()))[None,None]
with torch.inference_mode():cfg.model(t)
# New order after interruption; retain all completed work. Primary remaining baseline and
# default single; secondary read-ahead pairs with a fair cache, as preregistered.
for mode,i in [('split_shared',2),('prefetch',0),('single',3),('prefetch',1),('split_shared',4),('fused',5),('split_local',6)]:
 if mode=='prefetch':
  if any(x['trial']==i for x in pr):continue
  out=pf.run(i,cfg,device);pr.append(out);q.write_text(json.dumps(pr,indent=2));print('RESULT',json.dumps(out),flush=True)
 else:
  if any(x['trial']==i for x in records):continue
  out=base.run(mode,i,cfg,device);records.append(out);r.write_text(json.dumps(records,indent=2));print('RESULT',json.dumps(out),flush=True)
  match=[p for p in records if p['mode']!='single']
  assert all(p['float_sha256']==match[0]['float_sha256'] and p['tiff_sha256']==match[0]['tiff_sha256'] for p in match)
 # bounded stopping option, checked ONLY after completed trial, if host time constrains.
 if Path('stop-after-trial').exists():break
