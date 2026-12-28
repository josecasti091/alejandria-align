import json,numpy as np,hashlib
from pathlib import Path
from acquire_crop import label
p=json.load(open('remote-plan.json'));y,x=p['roi_yx_level2'];H,W=p['roi_h_w'];records={};a={}
expected={r['url']:r['sha256'] for r in json.load(open('large/source-receipts.json'))}
for role in ['inklabels','supervision','validation']:
 arr,recs,n=label(role)
 for rec in recs:assert expected[rec['url']]==rec['sha256']
 a[role]=arr[y:y+H,x:x+W]>0;records[role]=recs
np.savez_compressed('remote-private-labels.npz',labels=a['inklabels'],valid=a['supervision']&a['validation'])
q=a['supervision']&a['validation'];r={'pixels':int(q.sum()),'positive':int((q&a['inklabels']).sum()),'negative':int((q&~a['inklabels']).sum()),'receipts':records,'note':'matching official 20260918 reference at L2, exact source hash; no use in source or prediction'}
Path('remote-label-receipts.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
