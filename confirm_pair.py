"""One bounded confirmation pair after HTTP 503 cooldown; no retries on error.
Reversed pair order: prefetch first, then shared cached split.
"""
import json,numpy as np,torch,time
from pathlib import Path
import benchmark_remote as base
import benchmark_prefetch as pf
from vesuvius.image_proc.intensity.normalization import normalize_robust
r=Path('remote-runs.json');q=Path('remote-prefetch-runs.json')
records=json.loads(r.read_text());pr=json.loads(q.read_text())
assert len(records)==3 and len(pr)==1
cfg,device=base.setup()
data=np.load('reference-prepared.npy',mmap_mode='r')
t=torch.from_numpy(normalize_robust(np.asarray(data[2:19,:128,:128]).copy()))[None,None]
with torch.inference_mode():cfg.model(t)
out=pf.run(1,cfg,device);pr.append(out);q.write_text(json.dumps(pr,indent=2));print('RESULT',json.dumps(out),flush=True)
out=base.run('split_shared',4,cfg,device);assert out['float_sha256']==records[0]['float_sha256'] and out['tiff_sha256']==records[0]['tiff_sha256'];records.append(out);r.write_text(json.dumps(records,indent=2));print('RESULT',json.dumps(out),flush=True)
