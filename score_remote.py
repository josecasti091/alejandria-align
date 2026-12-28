"""Numerical analysis of recorded real remote runs (no source pixels distributed)."""
import numpy as np, json, statistics,hashlib
from pathlib import Path
import tifffile
from sklearn.metrics import average_precision_score,roc_auc_score
records=json.load(open('remote-runs.json'));records+=json.load(open('remote-prefetch-runs.json')) if Path('remote-prefetch-runs.json').exists() else [];P=json.load(open('remote-plan.json'));r=json.load(open('remote-reference.json'))
with np.load('remote-private-labels.npz',allow_pickle=False) as a:Y=a['labels'];valid=a['valid']
M=tifffile.imread('remote-occupancy.tif')>0;mask=valid&M;y=Y[mask]
assert min(y.sum(),(~y).sum())>500
def manual(y,s):
 o=np.argsort(s,kind='stable')[::-1];y=y[o];s=s[o];ends=np.r_[np.flatnonzero(s[1:]!=s[:-1])+1,len(s)]
 n=np.diff(np.r_[0,ends]);t=np.diff(np.r_[0,np.cumsum(y,dtype=np.int64)[ends-1]]);f=n-t;P=int(t.sum());N=int(f.sum())
 return float(np.sum(t*np.cumsum(t)/np.cumsum(n))/P),float(np.sum(t*(N-np.cumsum(f)+.5*f))/(P*N))
for a in records:
 p=a['prefix'];s=tifffile.imread(p+'-float.tif');u=tifffile.imread(p+'.tif')
 assert hashlib.sha256(s.tobytes()).hexdigest()==a['float_sha256']
 assert hashlib.sha256(u.tobytes()).hexdigest()==a['tiff_sha256']
 v=s[mask];ap=float(average_precision_score(y,v));auc=float(roc_auc_score(y,v));aa,uu=manual(y,v);assert max(abs(ap-aa),abs(auc-uu))<1e-12
 sel=v>=.5
 a.update({'ap':ap,'auc':auc,'true_pos':int((sel&y).sum()),'false_pos':int((sel&~y).sum()),'false_neg':int((~sel&y).sum()),'true_neg':int((~sel&~y).sum()),'metric_audit_max_difference':max(abs(ap-aa),abs(auc-uu))})
modes={}
for k in dict.fromkeys(a['mode'] for a in records):
 aa=[a for a in records if a['mode']==k]
 modes[k]={'n':len(aa),'median_seconds':statistics.median(a['seconds'] for a in aa),'median_network_seconds':statistics.median(a['metrics']['http_seconds'] for a in aa),'requests':[a['metrics']['requests'] for a in aa],'payload_bytes':[a['metrics']['bytes'] for a in aa],'absent_requests':[a['metrics'].get('absent_requests',0) for a in aa],'median_app_cache_peak_bytes':statistics.median(a['peak_cache_bytes_sum'] for a in aa),'ap':aa[0]['ap'],'auc':aa[0]['auc'],'hashes':[a['float_sha256'] for a in aa]}
two=[a for a in records if a['mode']!='single'];exact=len(two)>=2 and len({a['float_sha256'] for a in two})==1 and len({a['tiff_sha256'] for a in two})==1
compare={}
for k in ('split_local','split_shared'):
 if k in modes and 'fused' in modes:
  a=modes[k];b=modes['fused'];compare[k]={'wall_reduction':1-b['median_seconds']/a['median_seconds'],'payload_reduction':1-statistics.median(b['payload_bytes'])/statistics.median(a['payload_bytes']),'request_reduction':1-statistics.median(b['requests'])/statistics.median(a['requests'])}
for k in ('split_local','split_shared','fused'):
 if k in modes and 'fused_prefetch' in modes:
  a=modes[k];b=modes['fused_prefetch'];compare['prefetch_vs_'+k]={'wall_reduction':1-b['median_seconds']/a['median_seconds'],'payload_reduction':1-statistics.median(b['payload_bytes'])/statistics.median(a['payload_bytes']),'request_reduction':1-statistics.median(b['requests'])/statistics.median(a['requests'])}
out={'evaluation_pixels':len(y),'label_pixels_before_occupancy':int(valid.sum()),'excluded_empty':int((valid&~M).sum()),'positive':int(y.sum()),'prevalence':float(y.mean()),'exact_two_window_maps':exact,'modes':modes,'comparisons':compare,'records':records}
Path('remote-results.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='records'},indent=2))
