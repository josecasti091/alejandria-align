"""Same V8 official patched inference, bounded concurrent native chunk read-ahead."""
import json,numpy as np,sys,time,hashlib
from pathlib import Path
import zarr,tifffile
from remote_store import RemotePreparedStore
from prefetch_store import ParallelFetcher,AsyncLRU
import benchmark_remote as base
from koine_machines.inference import infer
R=Path('.').resolve();P=base.P
def run(i,cfg,device):
 f=ParallelFetcher(P,base.expected,300);cache=AsyncLRU(f,16,2,4)
 prefix=f'remote-prefetch-{i}'
 args=infer.normalize_inference_paths(infer.parse_args(base.argv('sparse2fused',prefix)))
 original=base.ORIGINAL;oldget=infer.AlignFusedDepthDataset.__getitem__;seen=[]
 def opener(path):
  if str(path)!=base.marker:return original(path)
  return zarr.open_array(RemotePreparedStore(f,cache),mode='r')
 def get(ds,index):
  keys=[]
  for j in range(index,min(index+3,len(ds.blocks))):
   b=ds.blocks[j]
   for y in range(b.y0//128,(b.y0+b.valid_h-1)//128+1):
    for x in range(b.x0//128,(b.x0+b.valid_w-1)//128+1):
     if (y,x) not in keys:keys.append((y,x))
  cache.schedule(keys);return oldget(ds,index)
 infer.open_zarr_readonly=opener;infer.AlignFusedDepthDataset.__getitem__=get
 t=time.perf_counter()
 try:
  infer.infer_single_zarr(args=args,input_zarr=args.input_zarr,configured_model=cfg,device=device,output_tiff=args.output_tiff,layer_direction='forward')
  cache.finish()
 finally:
  infer.open_zarr_readonly=original;infer.AlignFusedDepthDataset.__getitem__=oldget
 sec=time.perf_counter()-t;met,recs=f.summary()
 raw=tifffile.imread(prefix+'-float.tif');u=tifffile.imread(prefix+'.tif')
 np.testing.assert_array_equal(np.floor(255*raw).astype(np.uint8),u)
 result={'trial':i,'mode':'fused_prefetch','method':'sparse2fused','seconds':sec,'metrics':met,'caches':[dict(cache.stats)],'peak_cache_bytes_sum':cache.stats['peak_bytes'],'peak_pending':cache.stats['peak_pending'],'float_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),'tiff_sha256':hashlib.sha256(u.tobytes()).hexdigest(),'prefix':prefix}
 # compare with recorded synchronous fused output (not only metrics).
 baseline=json.load(open('remote-runs.json'));z=next(x for x in baseline if x['mode']=='fused')
 assert result['float_sha256']==z['float_sha256'] and result['tiff_sha256']==z['tiff_sha256']
 Path(prefix+'-receipts.json').write_text(json.dumps(recs,indent=2));return result
if __name__=='__main__':
 cfg,device=base.setup()
 records=[]
 for i in range(2):
  r=run(i,cfg,device);records.append(r);Path('remote-prefetch-runs.json').write_text(json.dumps(records,indent=2));print('RESULT',json.dumps(r),flush=True)
