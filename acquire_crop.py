"""Read exact authorized public S3 level-2 label shard + surface chunks; no label fitting."""
import numpy as np,json,pathlib,hashlib,urllib.request,concurrent.futures,struct,math
from numcodecs import Blosc
import zarr
R=pathlib.Path('.').resolve();root='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/'

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def get(url,p,maxsize=32*1024*1024):
 p=R/p;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  b=urllib.request.urlopen(url,timeout=60).read(maxsize+1);assert len(b)<=maxsize;p.write_bytes(b)
 return dict(url=url,path=str(p.relative_to(R)),sha256=sha(p),bytes=p.stat().st_size)
def crc32c(b):
 c=0xffffffff
 for i in b:
  c^=i
  for _ in range(8):c=(c>>1)^(0x82f63b78 if c&1 else 0)
 return c^0xffffffff

def label(role):
 base=root+'ink-labels/2.403um-volume-20260319124803/20260918/'+role+'.zarr/'
 meta=get(base+'2/zarr.json','source-meta/'+role+'-2_zarr.json');metadata=json.load(open(R/meta['path']));assert metadata['zarr_format']==3 and metadata['shape']==[4115,4640];assert metadata['chunk_grid']['configuration']['chunk_shape']==[4608,5120];cfg=metadata['codecs'][0]['configuration'];assert cfg['chunk_shape']==[512,512] and cfg['index_location']=='end' and cfg['index_codecs'][1]['name']=='crc32c'
 rec=get(base+'2/c/0/0','raw/'+role+'-l2-shard');b=(R/rec['path']).read_bytes();q=b[-1444:];assert crc32c(q[:-4])==int.from_bytes(q[-4:],'little');s=np.frombuffer(q[:-4],dtype='<u8').reshape(9,10,2)
 out=np.zeros((4608,5120),np.uint8);codec=Blosc(cname='zstd',clevel=3,shuffle=Blosc.BITSHUFFLE);n=0
 for y in range(9):
  for x in range(10):
   off,size=map(int,s[y,x]);
   if off==2**64-1:assert size==2**64-1;continue
   assert 0<=off<=off+size<=len(b)-1444
   a=np.frombuffer(codec.decode(b[off:off+size]),np.uint8).reshape(512,512);out[y*512:(y+1)*512,x*512:(x+1)*512]=a;n+=1
 return out[:4115,:4640],[meta,rec],n

def main():
 rec=[];arrs={};counts={}
 for role in ['inklabels','supervision','validation']:
  arr,rs,n=label(role);arrs[role]=arr>0;rec+=rs;counts[role]=n
 Y=arrs['inklabels'];V=arrs['supervision']&arrs['validation'];candidates=[]
 for y in range(0,4115-255,128):
  for x in range(0,4640-255,128):
   sl=np.s_[y:y+256,x:x+256];v=V[sl];z=Y[sl];p=int((v&z).sum());n=int((v&~z).sum())
   if min(p,n)>=500:candidates.append((int((y-3200)**2+(x-2944)**2),y,x,p,n))
 assert candidates
 _,y,x,p,n=min(candidates);plan=dict(source='S3 exact original render, native L2',selection='nearest eligible 256x256 to prior fixed V6 approximate L2 Y3200 X2944; eligible min500 each class, before inference; no model scores',coord_yx=[y,x],shape=[109,256,256],class_pos=p,class_neg=n,candidates=len(candidates),label_chunks_decoded=counts,reference='S3 published 20260918 exact render target; label L2 decimated grid; intersection supervision,validation; authoritative labels not ink truth')
 pathlib.Path('crop-plan.json').write_text(json.dumps(plan,indent=2));print(plan,flush=True)
 for role,arr in arrs.items():np.save('mask-'+role+'.npy',arr[y:y+256,x:x+256])
 # Mask for inference is actual occupancy (not target class or supervision) from data itself.
 bdir=root+'surface-volumes/2.403um-0.22m-77keV-volume-20260319124803.zarr/'
 rec+=[get(bdir+'2/.zarray','source-meta/render-2_zarray'),get(bdir+'.zattrs','source-meta/render-zattrs')];m=json.load(open('source-meta/render-2_zarray'));assert m['shape']==[109,4115,4640] and m['chunks']==[109,128,128] and m['compressor'] is None
 tasks=[(iy,ix) for iy in range(y//128,y//128+2) for ix in range(x//128,x//128+2)];v=np.empty((109,256,256),np.uint8)
 def chunk(vv):
  iy,ix=vv;d=f'2/0/{iy}/{ix}';p='raw/render-'+d.replace('/','-');r=get(bdir+d,p,2*1024*1024);a=np.fromfile(p,dtype=np.uint8).reshape(109,128,128);return iy,ix,a,r
 with concurrent.futures.ThreadPoolExecutor(4) as ex:
  for iy,ix,a,r in ex.map(chunk,tasks):
   o1=(iy-y//128)*128;o2=(ix-x//128)*128;v[:,o1:o1+128,o2:o2+128]=a;rec.append(r)
 g=zarr.open_group('source-crop.zarr',mode='w');d=g.create_dataset('2',data=v,chunks=(109,128,128),dtype=np.uint8,compressor=None);g.attrs.update({'source_original':bdir,'source_native_coordinates_yx':[y*4,x*4],'source_level':2,'origin_yx_level2':[y,x],'source_receipts':rec,'source_shape_zyx':m['shape']})
 # deterministic all-patch occupancy mask; no drawing or filling missing tissue.
 import tifffile
 mask=(v>0).any(0);tifffile.imwrite('occupancy.tif',mask.astype(np.uint8)*255);np.save('mask-occupancy.npy',mask)
 plan['occupancy_pixels']=int(mask.sum());plan['eval_zero_ct']=int((~mask&V[y:y+256,x:x+256]).sum());assert not plan['eval_zero_ct']
 pathlib.Path('crop-plan.json').write_text(json.dumps(plan,indent=2));pathlib.Path('source-receipts.json').write_text(json.dumps(rec,indent=2));print('verified real CT',v.shape,'occupancy',mask.sum(),flush=True)
if __name__=='__main__':main()
