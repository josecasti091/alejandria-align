import json,collections,hashlib
from pathlib import Path
from statistics import median
R=Path('.');ref=json.load(open('remote-reference.json'));expected={x['key']:x for x in ref['receipts']}
assert len(expected)==64
records=json.load(open('remote-runs.json'))
if Path('remote-prefetch-runs.json').exists():records+=json.load(open('remote-prefetch-runs.json'))
summary=[]
for r in records:
 p=r['prefix'];rows=json.load(open(p+'-receipts.json'));cnt=collections.Counter()
 for x in rows:
  k=x['key'];orig=expected[k]
  assert x['sha256']==orig['sha256'] and x['bytes']==orig['bytes']
  assert x.get('status',200)==orig.get('status',200)
  cnt[k]+=1
 assert len(rows)==r['metrics']['requests'] and sum(x['bytes'] for x in rows)==r['metrics']['bytes']
 assert set(cnt)==set(expected)
 record={'prefix':p,'unique_native_keys':len(cnt),'requests':len(rows),'payload_bytes':sum(x['bytes'] for x in rows),'missing_fill_requests':sum(x.get('status',200)==404 for x in rows),'max_gets_per_key':max(cnt.values()),'min_gets_per_key':min(cnt.values())}
 if r['mode']=='split_local':assert all(v==2 for v in cnt.values())
 else:assert all(v==1 for v in cnt.values())
 summary.append(record)
out={'all_receipts_checked':True,'trials':summary,'total_get_receipts_checked':sum(x['requests'] for x in summary),'total_ct_payload_bytes':sum(x['payload_bytes'] for x in summary)}
Path('remote-receipt-audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
