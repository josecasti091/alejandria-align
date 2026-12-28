"""Reapply pinned V7 patch then add V8 fused Zarr datasets and optional batched forward."""
import hashlib,difflib
from pathlib import Path
p=Path('worktree/ink-detection/koine_machines/inference/infer.py')
v7=p.read_text()
assert hashlib.sha256(v7.encode()).hexdigest()=="579ddd94ba4adbc5d44a25c63377d830d7dee81659bcdd7ce77d904dc6de5612"
s=v7
def rep(a,b):
 global s
 assert s.count(a)==1,(s.count(a),a[:100])
 s=s.replace(a,b)
rep('choices=("single", "dense5", "sparse2sym")','choices=("single", "dense5", "sparse2sym", "sparse2fused", "sparse2batch")')
rep('if mode not in ("dense5", "sparse2sym"):', 'if mode not in ("dense5", "sparse2sym", "sparse2fused", "sparse2batch"):')
rep('def load_checkpoint_payload(checkpoint_path: Path | str) -> Any:', '''class AlignFusedDepthDataset(Dataset):
    """Equivalent V7 normalized windows from one contiguous official Zarr read.
    This is read fusion only: official normalization remains separate per window.
    Optional batching changes number of model dispatches, not sample count.
    """
    def __init__(self, *, reader, blocks, patch_size, preprocessing, sequences):
        self.reader=reader
        self.blocks=list(blocks)
        self.patch_size=int(patch_size)
        self.preprocessing=preprocessing
        self.sequences=tuple(np.array(seq,dtype=np.int64) for seq in sequences)
        lookup={int(z):i for i,z in enumerate(reader.layer_indices)}
        self.indices=tuple(np.array([lookup[int(z)] for z in seq],dtype=np.int64) for seq in self.sequences)
        if len(self.indices)!=2 or any(len(idx)!=17 or not np.all(np.diff(idx)==1) for idx in self.indices):
            raise ValueError("V8 requires two real contiguous windows")
    def __len__(self):
        return len(self.blocks)
    def __getitem__(self,index):
        block=self.blocks[index]
        raw=self.reader.read(block.y0,block.x0,self.patch_size,self.patch_size)
        images=[]
        nonempty=False
        for indices in self.indices:
            patch=raw[...,int(indices[0]):int(indices[-1])+1]
            nonempty=nonempty or bool(patch.any())
            patch=np.moveaxis(patch,-1,0)
            if self.preprocessing=="tifxyz_robust":
                from vesuvius.image_proc.intensity.normalization import normalize_robust
                # Explicit copy: same contiguous memory layout as official separate read,
                # independently normalized for each window, without aliasing union source.
                patch=normalize_robust(np.moveaxis(np.moveaxis(patch,0,-1).copy(order="C"), -1, 0))
            else:
                patch=np.ascontiguousarray(patch,dtype=np.float32)
                patch*=1.0/255.0
            images.append(torch.from_numpy(patch).unsqueeze(0))
        meta=torch.tensor([block.y0,block.x0,block.valid_h,block.valid_w,int(nonempty)],dtype=torch.int64)
        return torch.stack(images,dim=0),meta


def load_checkpoint_payload(checkpoint_path: Path | str) -> Any:''')
# Official robust normalizer expects identical array shape/strides, not just values;
# maintain same transpose of contiguous HWD and no shared alias.
rep('        patch = self.reader.read(block.y0, block.x0, self.patch_h, self.patch_w)',
    '        patch = self.reader.read(block.y0, block.x0, self.patch_h, self.patch_w)')
# Add explicit optional function kwarg in exact single function signature.
rep('    tta_batch_size: int | None = None,\n) -> None:', '    tta_batch_size: int | None = None,\n    align_batched: bool = False,\n) -> None:')
rep('    align_forward_calls = 0','    align_forward_calls = 0\n    align_sample_count = 0\n    align_patch_count = 0')
rep('            images = images.to(device, non_blocking=True)\n            if images.ndim == 6:', '            images = images.to(device, non_blocking=True)\n            align_patch_count += int(images.shape[0])\n            if images.ndim == 6:')
rep('''                values = []
                for index in range(images.shape[1]):
                    align_forward_calls += 1
                    logits = model(images[:, index])
                    prob, logged_resize = logits_to_probabilities(
                        logits, image_hw=tuple(int(v) for v in images.shape[-2:]), logged_resize=logged_resize)
                    values.append(prob)
                probs_t = torch.stack(values, dim=0).mean(dim=0)''','''                b,e=int(images.shape[0]),int(images.shape[1])
                align_sample_count+=b*e
                if align_batched:
                    align_forward_calls+=1
                    logits=model(images.reshape(b*e,*images.shape[2:]))
                    probs_t,logged_resize=logits_to_probabilities(logits,image_hw=tuple(int(v) for v in images.shape[-2:]),logged_resize=logged_resize)
                    probs_t=probs_t.reshape(b,e,*probs_t.shape[1:]).mean(dim=1)
                else:
                    values = []
                    for index in range(images.shape[1]):
                        align_forward_calls += 1
                        logits = model(images[:, index])
                        prob, logged_resize = logits_to_probabilities(
                            logits, image_hw=tuple(int(v) for v in images.shape[-2:]), logged_resize=logged_resize)
                        values.append(prob)
                    probs_t = torch.stack(values, dim=0).mean(dim=0)''')
rep('''            else:
                logits = model(images)
                probs_t, logged_resize = logits_to_probabilities(''','''            else:
                align_forward_calls+=1
                align_sample_count+=int(images.shape[0])
                logits = model(images)
                probs_t, logged_resize = logits_to_probabilities(''')
rep('''    if align_forward_calls:
        LOGGER.info("ALIGN CNN forward calls=%d", align_forward_calls)''','''    if align_forward_calls:
        LOGGER.info("ALIGN CNN forward calls=%d", align_forward_calls)
        LOGGER.info("ALIGN model samples=%d occupied patches=%d",align_sample_count,align_patch_count)''')
rep('''        datasets = []
        for seq in sequences:
            window_reader = OmeZarrPatchReader(
                input_path=input_zarr, resolution=resolution, depth_axis_first=depth_axis_first,
                height=height, width=width, layer_indices=seq, output_depth=in_chans,
                preprocessing=configured_model.preprocessing)
            datasets.append(OmeZarrBlockDataset(reader=window_reader, blocks=blocks,
                                                patch_size=patch_size, preprocessing=configured_model.preprocessing))
        dataset = AlignDepthDataset(datasets)''','''        if align_mode in ("sparse2fused", "sparse2batch"):
            union_seq=np.arange(21,dtype=np.int64)[1:20]
            if layer_direction=="reverse":
                union_seq=union_seq[::-1].copy()
            shared_reader=OmeZarrPatchReader(input_path=input_zarr,resolution=resolution,
                depth_axis_first=depth_axis_first,height=height,width=width,
                layer_indices=union_seq,output_depth=19,preprocessing=configured_model.preprocessing)
            dataset=AlignFusedDepthDataset(reader=shared_reader,blocks=blocks,
                patch_size=patch_size,preprocessing=configured_model.preprocessing,sequences=sequences)
            LOGGER.info("ALIGN fused Zarr depth reads: 1 per candidate tile; depth=19, tiles=%d",len(dataset))
        else:
            datasets = []
            for seq in sequences:
                window_reader = OmeZarrPatchReader(
                    input_path=input_zarr, resolution=resolution, depth_axis_first=depth_axis_first,
                    height=height, width=width, layer_indices=seq, output_depth=in_chans,
                    preprocessing=configured_model.preprocessing)
                datasets.append(OmeZarrBlockDataset(reader=window_reader, blocks=blocks,
                                                    patch_size=patch_size, preprocessing=configured_model.preprocessing))
            dataset = AlignDepthDataset(datasets)''')
rep('                tta_batch_size=args.tta_batch_size,\n            )','                tta_batch_size=args.tta_batch_size,\n                align_batched=align_mode=="sparse2batch",\n            )')
p.write_text(s)
Path('align-v8-delta.patch').write_text(''.join(difflib.unified_diff(v7.splitlines(True),s.splitlines(True),fromfile='a/ink-detection/koine_machines/inference/infer.py',tofile='b/ink-detection/koine_machines/inference/infer.py')))
print(hashlib.sha256(s.encode()).hexdigest())
