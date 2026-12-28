"""Apply narrowly scoped opt-in depth ensemble and local security/benchmark hooks to pinned infer.py."""
from pathlib import Path
import hashlib,difflib
p=Path('worktree/ink-detection/koine_machines/inference/infer.py');orig=Path('original/infer.py').read_text();assert hashlib.sha256(orig.encode()).hexdigest()=='bfe6b3071c36f664d290f7a99b3294984250ea61a710b96138a0ee41dc1d28a8';s=orig

def rep(old,new):
 global s
 assert s.count(old)==1,(s.count(old),old[:100]);s=s.replace(old,new,1)
rep('    parser.add_argument("--layer-start", type=int, default=None)', '''    # Experimental opt-in only: normal single-window default remains unchanged.
    parser.add_argument("--align-depth-ensemble", choices=("single", "dense5", "sparse2sym"), default="single",
                        help="ALIGN experiment: 21 pooled layers, central five 17-plane windows or two symmetric windows.")
    parser.add_argument("--align-float-output", type=Path, default=None,
                        help="Optional unquantized probability TIFF sidecar for bounded research crops.")
    parser.add_argument("--layer-start", type=int, default=None)''')
rep('    if args.tta_batch_size is not None and int(args.tta_batch_size) <= 0:', '''    if args.align_depth_ensemble != "single":
        if args.layer_start is not None or args.layer_end is not None:
            parser.error("--align-depth-ensemble requires the complete 21-layer source")
        if args.tta_mirror:
            parser.error("--align-depth-ensemble experimental mode does not mix mirror TTA")
        if args.direction == "both" or args.folder is not None:
            parser.error("--align-depth-ensemble requires explicitly one direction and one source")
    if args.align_float_output is not None and (args.direction == "both" or args.folder is not None):
        parser.error("float sidecar requires one direction and one source")
    if args.tta_batch_size is not None and int(args.tta_batch_size) <= 0:''')
rep('def load_checkpoint_payload(checkpoint_path: Path | str) -> Any:\n    try:\n        return torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)\n    except TypeError:\n        return torch.load(str(checkpoint_path), map_location="cpu")', '''def load_checkpoint_payload(checkpoint_path: Path | str) -> Any:
    # Local validation security restriction: only the pinned public checkpoint.
    import hashlib
    expected = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"
    with Path(checkpoint_path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Checkpoint is not the pinned audited ink_9um model")
    return torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)''')
rep('    incompat = base_model.load_state_dict(state_dict, strict=False)', '    incompat = base_model.load_state_dict(state_dict, strict=True)')
rep('def load_checkpoint_payload(checkpoint_path: Path | str) -> Any:', '''def align_window_indices(depth: int, in_chans: int, direction: str, mode: str) -> tuple[np.ndarray, ...]:
    """Use real contiguous windows; never silently pad or extrapolate depth."""
    if (depth, in_chans) != (21, 17) or direction not in ("forward", "reverse"):
        raise ValueError("ALIGN requires 21 pooled layers, 17 model layers, and one explicit direction")
    if mode not in ("dense5", "sparse2sym"):
        raise ValueError("Unsupported ensemble")
    seq = np.arange(depth, dtype=np.int64)
    if direction == "reverse":
        seq = seq[::-1]
    starts = (0, 1, 2, 3, 4) if mode == "dense5" else (1, 3)
    return tuple(seq[start:start+in_chans].copy() for start in starts)


class AlignDepthDataset(Dataset):
    """Keep official read/normalization per window, stack along E only."""
    def __init__(self, datasets: Sequence[OmeZarrBlockDataset]):
        self.datasets = tuple(datasets)
        if len(self.datasets) not in (2, 5) or len(set(map(len, self.datasets))) != 1:
            raise ValueError("Unexpected ensemble dataset")
    def __len__(self):
        return len(self.datasets[0])
    def __getitem__(self, index):
        items = [dataset[index] for dataset in self.datasets]
        images = torch.stack([item[0] for item in items], dim=0)
        meta = items[0][1].clone()
        if any(not torch.equal(meta[:4], item[1][:4]) for item in items[1:]):
            raise RuntimeError("Different spatial windows across ensemble")
        # A patch is eligible if any selected real depth window contains content.
        meta[4] = int(any(bool(item[1][4]) for item in items))
        return images, meta


def load_checkpoint_payload(checkpoint_path: Path | str) -> Any:''')
rep('    with torch.inference_mode(), amp_context:\n        for images, meta in tqdm(loader, desc="Infer", unit="block"):', '''    align_forward_calls = 0
    with torch.inference_mode(), amp_context:
        for images, meta in tqdm(loader, desc="Infer", unit="block"):''')
rep('            if tta_axes:\n                probs_t, logged_resize = predict_with_mirror_tta(', '''            if images.ndim == 6:  # [B,E,C,Z,H,W], opt-in only
                if tta_axes:
                    raise ValueError("ALIGN cannot combine this experimental depth schedule with mirror TTA")
                values = []
                for index in range(images.shape[1]):
                    align_forward_calls += 1
                    logits = model(images[:, index])
                    prob, logged_resize = logits_to_probabilities(
                        logits, image_hw=tuple(int(v) for v in images.shape[-2:]), logged_resize=logged_resize)
                    values.append(prob)
                probs_t = torch.stack(values, dim=0).mean(dim=0)
            elif tta_axes:
                probs_t, logged_resize = predict_with_mirror_tta(''')
rep('                    tile_weights=tile_weights,\n                )\n\n\ndef iter_probability_tiles', '''                    tile_weights=tile_weights,
                )
    if align_forward_calls:
        LOGGER.info("ALIGN CNN forward calls=%d", align_forward_calls)


def iter_probability_tiles''')
rep('    effective_batch_size = int(args.batch_size) * max(1, len(requested_gpu_ids))', '''    align_mode = str(getattr(args, "align_depth_ensemble", "single"))
    if align_mode != "single":
        sequences = align_window_indices(depth, in_chans, layer_direction, align_mode)
        LOGGER.info("ALIGN real contiguous source layer windows=%s", [a.tolist() for a in sequences])
        datasets = []
        for seq in sequences:
            window_reader = OmeZarrPatchReader(
                input_path=input_zarr, resolution=resolution, depth_axis_first=depth_axis_first,
                height=height, width=width, layer_indices=seq, output_depth=in_chans,
                preprocessing=configured_model.preprocessing)
            datasets.append(OmeZarrBlockDataset(reader=window_reader, blocks=blocks,
                                                patch_size=patch_size, preprocessing=configured_model.preprocessing))
        dataset = AlignDepthDataset(datasets)
    effective_batch_size = int(args.batch_size) * max(1, len(requested_gpu_ids))''')
rep('        write_output_tiff(prob_sum_store, weight_sum_store, output_tiff, tiff_tile_shape)\n        LOGGER.info("Wrote %s", output_tiff)', '''        write_output_tiff(prob_sum_store, weight_sum_store, output_tiff, tiff_tile_shape)
        float_output = getattr(args, "align_float_output", None)
        if float_output is not None:
            # float sidecar is bounded to avoid allocating whole-scroll arrays.
            if height * width > 4_194_304:
                raise ValueError("Float diagnostic is restricted to bounded research crops")
            prob = np.asarray(prob_sum_store[:], dtype=np.float32)
            weights = np.asarray(weight_sum_store[:], dtype=np.float32)
            np.divide(prob, weights, out=prob, where=weights > 1e-6)
            np.clip(prob, 0.0, 1.0, out=prob)
            if not np.isfinite(prob).all():
                raise ValueError("Nonfinite probability map")
            tifffile.imwrite(str(float_output), prob, dtype=np.float32, metadata=None)
        LOGGER.info("Wrote %s", output_tiff)''')
p.write_text(s);Path('align-v7-infer.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),fromfile='a/ink-detection/koine_machines/inference/infer.py',tofile='b/ink-detection/koine_machines/inference/infer.py')));print('patched',hashlib.sha256(s.encode()).hexdigest(),len(s))
