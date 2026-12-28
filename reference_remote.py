"""Fetch exactly the 64 preselected raw chunks once to validate geometry & occupancy.
This untimed setup reference is not used as source of any timed remote inference.
"""
import json,numpy as np,hashlib,time,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from remote_store import Fetcher,pool
import zarr,tifffile
P=json.load(open('remote-plan.json'));B=P['source'];H,W=P['roi_h_w'];expected={}
for rec in json.load(open('large/source-receipts.json'))+json.load(open('source-receipts.json')):
 if rec['url'].startswith(B):expected[rec['url'][len(B):]]=rec['sha256']
meta=requests.get(B+'2/.zarray',timeout=30);meta.raise_for_status();m=meta.json()
assert list(m['shape'])==P['source_expected_shape'] and list(m['chunks'])==P['source_chunk_shape'] and m['compressor'] is None and m['dtype']=='|u1' and m['order']=='C' and m['fill_value']==0
assert hashlib.sha256(meta.content).hexdigest()==expected['2/.zarray']
Path('remote-meta.json').write_text(json.dumps(m,indent=2))
# each worker independent session; no application cache. Bound 4 simultaneous requests.
def get(pair):
 y,x=pair;ft=Fetcher(P,dict(expected),1);data=ft.fetch(y,x);return y,x,data,ft.receipts[0],dict(ft.metrics)
raw=np.empty((109,H,W),np.uint8);prepared=np.empty((21,H,W),np.uint8);receipts=[]
t0=time.perf_counter()
with ThreadPoolExecutor(max_workers=4) as ex:
 for y,x,b,rec,met in ex.map(get,[(y,x) for y in range(H//128) for x in range(W//128)]):
  a=np.frombuffer(b,dtype=np.uint8).reshape(109,128,128)
  raw[:,y*128:(y+1)*128,x*128:(x+1)*128]=a
  prepared[:,y*128:(y+1)*128,x*128:(x+1)*128]=np.frombuffer(pool(b),np.uint8).reshape(21,128,128)
  receipts.append(rec);print('reference',len(receipts),rec['key'],flush=True)
setup=time.perf_counter()-t0
z=zarr.open_group('reference-source.zarr',mode='w');z.create_dataset('2',data=raw,chunks=(109,128,128),compressor=None,dtype=np.uint8)
np.save('reference-prepared.npy',prepared);mask=(raw>0).any(0);tifffile.imwrite('remote-occupancy.tif',mask.astype(np.uint8)*255)
Path('remote-reference.json').write_text(json.dumps({'shape':list(raw.shape),'coordinates_yx':P['roi_yx_level2'],'raw_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),'prepared_sha256':hashlib.sha256(prepared.tobytes()).hexdigest(),'occupancy_pixels':int(mask.sum()),'reference_setup_seconds':setup,'receipts':receipts},indent=2))
print('reference ready',len(receipts),'chunks',setup,'seconds',flush=True)
