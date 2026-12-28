"""Launch pinned official module; fail-closed optional model branch stubs and CPU-thread cap.
The 34.5M-parameter CNN doesn't instantiate Primus/DINO models. The stubs raise if invoked.
Args passed directly to official parser/main; no custom tiling or model logic here.
"""
import sys, pathlib,types,runpy,os
R=pathlib.Path(__file__).parent
sys.path[:0]=[str(R/'worktree/ink-detection'),str(R/'worktree/vesuvius/src')]
import torch
from torch import nn
class Unavailable(nn.Module):
 def __init__(self,*args,**kwargs):raise RuntimeError('unused optional branch unexpectedly requested; abort')
def fail(*a,**k):raise RuntimeError('unused optional DINO branch requested; abort')
for name,attrs in [('vesuvius.models.build.primus_wrapper',dict(PrimusEncoder=Unavailable,PrimusDecoder=Unavailable)),('vesuvius.models.build.pretrained_backbones.dinov2',dict(build_dinov2_backbone=fail,build_dinov2_decoder=fail))]:
 m=types.ModuleType(name);m.__dict__.update(attrs);sys.modules[name]=m
torch.set_num_threads(3);torch.set_num_interop_threads(1)
if __name__=='__main__':runpy.run_module('koine_machines.inference.infer',run_name='__main__')
