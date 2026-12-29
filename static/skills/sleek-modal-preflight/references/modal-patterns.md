# Modal Pre-Flight Patterns & Budget Sizing

Compact copy-paste reference snippets for `sleek-modal-preflight`.

## 1. Timeout & Budget Sizing Formula (Gates 7 & 8)

Check current per-second Modal SKU rates (example reference rates: B200 `~$0.002081/s`, B300 `~$0.002500/s`, A100-80GB `~$0.000747/s`) and enforce a hard `--max-usd` ceiling before launch:

```python
import math

steady_train_s = peak_step_s * 1.10 * n_steps          # +10% thermal sustained-clock margin
raw_est_s = steady_train_s + eval_s + ckpt_s + 90.0    # include evals, commits, startup
timeout_s = int(math.ceil(raw_est_s * 1.30))           # >= 1.30x safety factor
est_usd = timeout_s * price_usd_per_s
if est_usd > max_usd:
    raise SystemExit(f"Worst-case timeout cost ${est_usd:.2f} exceeds --max-usd ${max_usd:.2f}")
```

For `> 15 min` jobs, attach a dedicated `@app.function(..., timeout=timeout_s, max_containers=1, scaledown_window=2)` with persistent Modal Volumes.

## 2. CPU-Only Persistent Dataset Volume Cacher (`gpu=None`)

```python
import hashlib, json, os
from pathlib import Path
import modal

data_vol = modal.Volume.from_name("my-dataset-vol", create_if_missing=True)
app = modal.App("my-dataset-cacher")

def _sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while buf := fh.read(chunk):
            h.update(buf)
    return h.hexdigest()

@app.function(gpu=None, cpu=4.0, memory=8192, volumes={"/data": data_vol}, timeout=1800)
def populate_volume(expected: dict[str, tuple[int, str]]) -> dict:
    data_vol.reload()
    manifest: dict[str, dict] = {}
    for rel, (exp_bytes, exp_sha) in expected.items():
        dst = Path("/data") / rel
        if not dst.is_file() or dst.stat().st_size != exp_bytes:
            tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
            download_to(rel, tmp)                      # your HF / HTTP fetch
            os.replace(tmp, dst)
        got_sha = _sha256(dst)
        if exp_sha and got_sha != exp_sha:
            raise ValueError(f"{rel}: sha256 mismatch ({got_sha} != {exp_sha})")
        manifest[rel] = {"bytes": dst.stat().st_size, "sha256": got_sha}
    tmp_m = Path("/data/.manifest.json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, Path("/data/manifest.json"))
    data_vol.commit()
    return manifest
```

## 3. Atomic `.npz` Checkpoint + Immediate `out_vol.commit()`

```python
import json, os
from pathlib import Path
import numpy as np

def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def atomic_save_trainer(trainer, path: Path, *, meta: dict, vol_commit_fn=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        trainer.save(tmp, meta=meta)                   # zero-pickle .npz
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    if vol_commit_fn is not None:
        vol_commit_fn()                                # persist immediately to Modal Volume
    return path

def read_npz_meta(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as npz:
            if "__meta_json__" not in npz.files:
                return None
            doc = json.loads(bytes(npz["__meta_json__"].tobytes()).decode("utf-8"))
            return dict(doc.get("meta") or {}) if int(doc.get("schema", 0)) == 1 else None
    except Exception:
        return None
```

## 4. Idempotent Resume Planner (`_plan_arm_resume`)

```python
def _plan_arm_resume(out_dir: Path, arm: str, *, stable_end_step: int, max_steps: int) -> dict:
    """Return skip flags so retries never re-bill finished trunks or branches."""
    arm_dir = out_dir / f"arm_{arm}"
    res_path = arm_dir / f"result_{arm}.json"
    if res_path.is_file():
        saved = json.loads(res_path.read_text(encoding="utf-8"))
        if saved.get("stable_end_step") == stable_end_step and saved.get("max_steps") == max_steps:
            return {"arm_done": True, "trunk_done": True, "trunk_resume_step": stable_end_step}

    trunk_ckpt = out_dir / f"ckpt_{arm}_trunk_s{stable_end_step:04d}.npz"
    meta = read_npz_meta(trunk_ckpt)
    trunk_done = bool(meta and int(meta.get("step", -1)) == stable_end_step)

    resume_step, resume_path = (stable_end_step, trunk_ckpt) if trunk_done else (0, None)
    if not trunk_done:
        for cand in sorted(out_dir.glob(f"ckpt_{arm}_trunk_s*.npz")):
            m = read_npz_meta(cand)
            step = int(m.get("step", -1)) if m else -1
            if 0 < step < stable_end_step and step > resume_step:
                resume_step, resume_path = step, cand

    branch_done = {}
    for br in ("branch_a", "branch_b"):
        p = out_dir / f"ckpt_{arm}_{br}_s{max_steps:04d}.npz"
        m = read_npz_meta(p)
        branch_done[br] = trunk_done and bool(m and int(m.get("step", -1)) == max_steps)

    return {
        "arm_done": False,
        "trunk_done": trunk_done,
        "trunk_resume_step": resume_step,
        "trunk_ckpt_path": resume_path,
        **branch_done,
    }
```

## 5. Hardware `cuEventRecord` Per-Kernel Profiler Hook (Modal-Safe, Zero `nsys`)

Modal's container sandbox drops CUPTI `.nsys-rep` captures. Wrap Sleek launch entry points with `sleek.cuda.Event(enable_timing=True)` instead (`0.5 µs` resolution, zero host sync mid-step, exact kernel names):

```python
from collections import defaultdict
import sleek
import sleek.ptx as _ptx
from sleek.kernel import CompiledAttention, CompiledKernel

def profile_step_events(step_fn, *, reps: int = 3) -> list[tuple[str, int, float]]:
    """Return sorted (kernel_name, launches_per_rep, total_ms_per_rep) via cuEventRecord."""
    records: list[tuple[str, sleek.cuda.Event, sleek.cuda.Event]] = []
    attn_depth = [0]
    orig_nk, orig_ck = _ptx.NativeKernel.launch, CompiledKernel.__call__
    orig_af, orig_ab = CompiledAttention.__call__, CompiledAttention.backward

    def wrap_nk(self, grid, block, args, *pos, **kw):
        if attn_depth[0] > 0:
            return orig_nk(self, grid, block, args, *pos, **kw)
        s, e = sleek.cuda.Event(enable_timing=True), sleek.cuda.Event(enable_timing=True)
        s.record(); out = orig_nk(self, grid, block, args, *pos, **kw); e.record()
        records.append((str(self.name), s, e))
        return out

    def wrap_ck(self, raster="N", *, stream=None, **tensors):
        if attn_depth[0] > 0:
            return orig_ck(self, raster, stream=stream, **tensors)
        prepared = self.prepare(raster, **tensors)
        s, e = sleek.cuda.Event(enable_timing=True), sleek.cuda.Event(enable_timing=True)
        s.record(); out = prepared(stream=stream); e.record()
        records.append((str(self.name), s, e))
        return out

    def wrap_attn(fn, suffix):
        def _inner(self, *pos, **kw):
            s, e = sleek.cuda.Event(enable_timing=True), sleek.cuda.Event(enable_timing=True)
            attn_depth[0] += 1
            try:
                s.record(); out = fn(self, *pos, **kw); e.record()
            finally:
                attn_depth[0] -= 1
            records.append((f"{self.name}_{suffix}", s, e))
            return out
        return _inner

    _ptx.NativeKernel.launch, CompiledKernel.__call__ = wrap_nk, wrap_ck
    CompiledAttention.__call__ = wrap_attn(orig_af, "fwd")
    CompiledAttention.backward = wrap_attn(orig_ab, "bwd")
    try:
        for _ in range(reps):
            step_fn()                                  # already warmed outside hook
        sleek.cuda.synchronize()
    finally:
        _ptx.NativeKernel.launch, CompiledKernel.__call__ = orig_nk, orig_ck
        CompiledAttention.__call__, CompiledAttention.backward = orig_af, orig_ab

    totals, counts = defaultdict(float), defaultdict(int)
    for name, s, e in records:
        totals[name] += float(s.elapsed_time(e))
        counts[name] += 1
    return sorted(
        ((k, counts[k] // reps, totals[k] / reps) for k in totals),
        key=lambda row: row[2],
        reverse=True,
    )
```
