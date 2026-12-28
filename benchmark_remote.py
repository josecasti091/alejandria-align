"""Actual official patched infer_single_zarr, with only source opener adapted.
CPU model loaded once, cold bounded app cache per trial. All real network acquisitions
are hashed against previously retrieved exact native source chunks.
"""
import json,numpy as np,sys,time,hashlib,statistics,os
from pathlib import Path
import zarr,tifffile
from remote_store import RemotePreparedStore,Fetcher,LRU
import cli # pins upstream imports and CPU thread limits
from koine_machines.inference import infer
import torch
R=Path('.').resolve();P=json.load(open('remote-plan.json'));ref=json.load(open('remote-reference.json'))
expected={r['key']:r['sha256'] for r in ref['receipts']}
ORIGINAL=infer.open_zarr_readonly;marker='remote-v9-crop.zarr'
def argv(mode,prefix):
 return [marker,str(R/'step-075000.pth'),prefix+'.tif','--direction','forward','--align-depth-ensemble',mode,'--align-float-output',prefix+'-float.tif','--mask-path','remote-occupancy.tif','--stride','64','--blend-mode','hann','--workers','0','--batch-size','1','--no-compile']
def setup():
 args=infer.normalize_inference_paths(infer.parse_args(argv('single','unused')))
 infer.configure_logging('INFO');torch.set_float32_matmul_precision('high')
 cfg=infer.configure_model(args);cfg,device,_=infer.prepare_model_for_inference(args=args,configured_model=cfg)
 assert str(device)=='cpu'
 return cfg,device
def run(mode,trial,cfg,device):
 f=Fetcher(P,dict(expected),300);caches=[];stores=[];shared=LRU(16) if mode=='split_shared' else None
 method='single' if mode=='single' else 'sparse2fused' if mode=='fused' else 'sparse2sym'
 prefix=f'remote-{trial}-{mode}'
 args=infer.normalize_inference_paths(infer.parse_args(argv(method,prefix)))
 def open_hook(path):
  if str(path)!=marker:return ORIGINAL(path)
  cache=shared if shared is not None else LRU(16)
  if not any(cache is q for q in caches):caches.append(cache)
  store=RemotePreparedStore(f,cache);stores.append(store)
  return zarr.open_array(store,mode='r')
 infer.open_zarr_readonly=open_hook
 t=time.perf_counter()
 try:
  infer.infer_single_zarr(args=args,input_zarr=args.input_zarr,configured_model=cfg,device=device,output_tiff=args.output_tiff,layer_direction='forward')
 finally:
  infer.open_zarr_readonly=ORIGINAL
 sec=time.perf_counter()-t
 raw=tifffile.imread(prefix+'-float.tif');u=tifffile.imread(prefix+'.tif')
 assert raw.shape==u.shape==tuple(P['roi_h_w']) and np.isfinite(raw).all()
 np.testing.assert_array_equal(np.floor(255*raw).astype(np.uint8),u)
 r={'trial':trial,'mode':mode,'method':method,'seconds':sec,'metrics':dict(f.metrics),'caches':[dict(c.stats) for c in caches],'peak_cache_bytes_sum':sum(c.stats['peak_bytes'] for c in caches),'opened_stores':len(stores),'float_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),'tiff_sha256':hashlib.sha256(u.tobytes()).hexdigest(),'prefix':prefix}
 Path(prefix+'-receipts.json').write_text(json.dumps(f.receipts,indent=2));f.session.close()
 return r
def main():
 cfg,device=setup();records=[]
 # A single warmup model pass on a real reference tile; not a timed remote test.
 from vesuvius.image_proc.intensity.normalization import normalize_robust
 data=np.load('reference-prepared.npy',mmap_mode='r')
 t=torch.from_numpy(normalize_robust(np.asarray(data[2:19,:128,:128]).copy()))[None,None]
 with torch.inference_mode():cfg.model(t)
 for i,mode in enumerate(P['order']):
  r=run(mode,i,cfg,device);records.append(r);Path('remote-runs.json').write_text(json.dumps(records,indent=2));print('RESULT',json.dumps(r),flush=True)
  if mode!='single':
   match=[p for p in records if p['mode']!='single']
   assert all(p['float_sha256']==match[0]['float_sha256'] and p['tiff_sha256']==match[0]['tiff_sha256'] for p in match)
if __name__=='__main__':main()
