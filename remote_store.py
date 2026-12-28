"""Read-only bounded Zarr v2 adapter over actual public native PHerc0841 chunks.
Streams only verified native chunks, pools 84 -> 21 with the official math.
No source pixels written by this adapter; no labels used.
"""
from collections import OrderedDict,Counter
from collections.abc import MutableMapping
from pathlib import Path
import numpy as np, requests, json, hashlib, time, re, xml.etree.ElementTree as ET
CHUNK=(109,128,128);RAW_SIZE=int(np.prod(CHUNK));PREP_SIZE=21*128*128
def hash_bytes(b):return hashlib.sha256(b).hexdigest()
def pool(raw):
    a=np.frombuffer(raw,dtype=np.uint8).reshape(CHUNK)
    v=np.rint(a[13:97].astype(np.float32).reshape(21,4,128,128).mean(axis=1)).astype(np.uint8)
    return v.tobytes(order='C')
class Fetcher:
    def __init__(self,plan,expected=None,max_requests=300):
        self.plan=plan;self.expected=expected if expected is not None else {};self.limit=max_requests
        self.session=requests.Session();self.metrics=Counter();self.receipts=[]
    def fetch(self,iy,ix):
        y0,x0=self.plan['roi_yx_level2'];h,w=self.plan['roi_h_w']
        if not (0<=iy<h//128 and 0<=ix<w//128):raise IndexError('outside approved ROI')
        key=f'2/0/{y0//128+iy}/{x0//128+ix}';url=self.plan['source']+key
        if self.metrics['requests']>=self.limit:raise RuntimeError('request cap')
        t=time.perf_counter();self.metrics['requests']+=1
        with self.session.get(url,timeout=(15,60),stream=True,headers={'Accept-Encoding':'identity'}) as r:
            if key in self.plan.get('confirmed_absent_keys',[]):
                if r.status_code!=404:raise RuntimeError('previously absent key changed: '+key)
                err=r.raw.read(4097);assert len(err)<=4096
                node=ET.fromstring(err);assert node.findtext('Code')=='NoSuchKey' and node.findtext('Key').endswith('/'+key)
                self.metrics['absent_requests']+=1;self.metrics['http_error_bytes']+=len(err);self.metrics['http_seconds']+=time.perf_counter()-t
                b=bytes(RAW_SIZE);h=hash_bytes(b)
                self.receipts.append({'key':key,'bytes':0,'sha256':h,'status':404,'meaning':'Zarr metadata fill, not measured CT','http_error_bytes':len(err)})
                if key in self.expected:assert self.expected[key]==h
                self.expected[key]=h;return b
            if r.status_code!=200:raise RuntimeError(f'HTTP {r.status_code} {key}')
            if int(r.headers.get('Content-Length',-1))!=RAW_SIZE:raise RuntimeError(f'unexpected content length {key}')
            b=r.raw.read(RAW_SIZE+1);etag=r.headers.get('ETag')
        if len(b)!=RAW_SIZE:raise RuntimeError('truncated chunk')
        h=hash_bytes(b)
        if key in self.expected and h!=self.expected[key]:raise RuntimeError('source changed '+key)
        self.expected[key]=h
        self.metrics['bytes']+=len(b);self.metrics['http_seconds']+=time.perf_counter()-t
        self.receipts.append({'key':key,'bytes':len(b),'sha256':h,'etag':etag})
        return b
class LRU:
    def __init__(self,capacity=16):
        self.capacity=capacity; self.items=OrderedDict();self.stats=Counter()
    def get(self,key,make):
        if key in self.items:
            self.stats['hits']+=1;v=self.items.pop(key); self.items[key]=v;return v
        self.stats['misses']+=1;v=make();self.items[key]=v
        if len(self.items)>self.capacity:self.items.popitem(last=False);self.stats['evictions']+=1
        self.stats['peak_bytes']=max(self.stats['peak_bytes'],len(self.items)*PREP_SIZE)
        return v
class RemotePreparedStore(MutableMapping):
    def __init__(self,fetcher,cache):
        self.fetcher=fetcher;self.cache=cache;H,W=fetcher.plan['roi_h_w'];assert H%128==0 and W%128==0
        self.ny=H//128;self.nx=W//128
        self.meta={'.zarray':json.dumps({'zarr_format':2,'shape':[21,H,W],'chunks':[21,128,128],'dtype':'|u1','compressor':None,'fill_value':0,'order':'C','filters':None,'dimension_separator':'.'}).encode(),'.zattrs':b'{}'}
    def coords(self,key):
        match=re.fullmatch(r'0\.(\d+)\.(\d+)',str(key))
        if not match:raise KeyError(key)
        y,x=map(int,match.groups())
        if not (0<=y<self.ny and 0<=x<self.nx):raise KeyError(key)
        return y,x
    def __contains__(self,key):
        if key in self.meta:return True
        try:self.coords(key);return True
        except KeyError:return False
    def __getitem__(self,key):
        if key in self.meta:return self.meta[key]
        y,x=self.coords(key)
        return self.cache.get((y,x),lambda:pool(self.fetcher.fetch(y,x)))
    def __iter__(self):
        yield from self.meta
        for y in range(self.ny):
            for x in range(self.nx):yield f'0.{y}.{x}'
    def __len__(self):return len(self.meta)+self.nx*self.ny
    def __setitem__(self,k,v):raise TypeError('read-only')
    def __delitem__(self,k):raise TypeError('read-only')
