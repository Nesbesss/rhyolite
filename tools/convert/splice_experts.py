"""Routed-expert layers of a qwen4exp pack rounded again as Q6_K or Q8_0 from a BF16, F16 or block-FP8 checkpoint, for
tools/convert/convert.py:

    python3 tools/convert/convert.py --splice PACK.rhyolite --experts-hi 0,1,38,39 [--experts-hi-type q6_k|q8_0] \\
        --checkpoint HF_DIR --out NEW.rhyolite [--workers N] [--force]

The layers named by --experts-hi take the checkpoint's values rounded once to the ggml type (blob: gate rows | up rows |
down rows, no scale tail; src/kernels/cpu/native_expert.cpp native_fmt); every other layer's blobs are copied from PACK
byte for byte, so a calibrated NVFP4 pack keeps its calibration everywhere it is not spliced. experts.layout is written
again (same version and columns, the spliced layers' types and blob sizes, every offset after the first spliced layer
moved) and meta gains an `experts_hi` record; every other section is copied byte for byte (its SHA-256 checked against
PACK's table). Only the spliced layers' tensors are read from the checkpoint, a few experts at a time, so its other
shards may be absent. Each spliced matrix is compared with PACK's copy of it: a source further than
checkpoint.HI_SPLICE_MISMATCH (relative RMS) from it is another model's or layer's, and nothing is written."""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import re
import time
from pathlib import Path

import numpy as np

import checkpoint as C
import model_sections as S
from model_file import COPY_CHUNK, ModelFile

A = "qwen4exp."
SPLICE_GROUP = 8          # experts per pool job
MIB = float(1 << 20)


def read_layout(text: str):
    """experts.layout -> (version, n_expert, [(layer, gu_type, d_type, offset, blob, up_type)]), checked as the engine
    checks it (expert_layout_load_text): every layer once, in order, contiguous."""
    version = n_expert = None
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            m = re.match(r"# experts v(\d+)", line)
            if m:
                version = int(m.group(1))
            m = re.search(r"\(n_expert (\d+)", line)
            if m:
                n_expert = int(m.group(1))
            continue
        f = line.split()
        if version is None or len(f) != (6 if version >= 7 else 5):
            raise S.ConvertError(f"experts.layout: a line the v{version} layout does not have: {line!r}")
        l, gt, dt, off, blob = (int(x) for x in f[:5])
        rows.append((l, gt, dt, off, blob, int(f[5]) if version >= 7 else gt))
    if version is None or n_expert is None or not rows:
        raise S.ConvertError("experts.layout has no `# experts vN: ... (n_expert N, ...)` header or no layers")
    if version > 7:
        raise S.ConvertError(f"experts.layout is v{version}; this converter writes up to v7")
    at = 0
    for i, (l, _, _, off, blob, _) in enumerate(rows):
        if l != i or off != at:
            raise S.ConvertError(f"experts.layout: line {i} is layer {l} at {off}; expected layer {i} at {at}")
        at += blob * n_expert
    return version, n_expert, rows


def layout_text(version: int, n_expert: int, rows) -> bytes:
    """The layout in the version PACK had (v7 when a layer's gate and up types differ), as model_sections writes it."""
    total = sum(r[4] for r in rows) * n_expert
    if version >= 7 or any(gt != ut for _, gt, _, _, _, ut in rows):
        head = ("# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert %d, total %d)\n"
                % (n_expert, total))
        return (head + "".join("%d %d %d %d %d %d\n" % r for r in rows)).encode("utf-8")
    if version == 6:
        return S.nvfp4_layout_text(n_expert, total, [r[:5] for r in rows])
    head = "# experts v5: layer gu_type d_type offset blob_bytes (n_expert %d, total %d)\n" % (n_expert, total)
    return (head + "".join("%d %d %d %d %d\n" % r[:5] for r in rows)).encode("utf-8")


def type_name(t: int) -> str:
    if t == S.NVFP4:
        return "NVFP4"
    if t in C.HI_TYPE_IDS:
        return C.HI_TYPES[C.HI_TYPE_IDS[t]][0]
    try:
        import ggufq
        return ggufq.GGMLQuantizationType(t).name
    except (ImportError, ValueError):
        return f"type {t}"


def layer_name(gt: int, dt: int, ut: int) -> str:
    return type_name(gt) if gt == dt == ut else f"{type_name(gt)}+{type_name(ut)}/{type_name(dt)}"


class Plan:
    """What a splice does: PACK's layout, the new one, and the checkpoint's tensors for the spliced layers."""

    def __init__(self, a, src: Path):
        self.src = src
        self.base = ModelFile(str(src))
        self.meta = json.loads(self.base.read("meta"))
        kv = self.meta.get("gguf_kv") or {}
        if kv.get("general.architecture") != "qwen4exp":
            raise S.ConvertError(f"{src} is no qwen4exp pack")
        if "experts" not in self.base.sections or "experts.layout" not in self.base.sections:
            raise S.ConvertError(f"{src} has no routed experts (a dense model)")
        try:
            self.n_layers, self.h, self.ff = (int(kv[A + k]) for k in ("block_count", "embedding_length",
                                                                         "expert_feed_forward_length"))
        except (KeyError, TypeError, ValueError) as e:
            raise S.ConvertError(f"{src}: the metadata has no usable {e}")
        self.version, self.n_expert, self.old = read_layout(self.base.read("experts.layout").decode("utf-8"))
        if len(self.old) != self.n_layers:
            raise S.ConvertError(f"{src}: experts.layout lists {len(self.old)} layers, the model has {self.n_layers}")
        self.e_off, e_size = self.base.section("experts")
        if sum(r[4] for r in self.old) * self.n_expert != e_size:
            raise S.ConvertError(f"{src}: experts.layout totals {sum(r[4] for r in self.old) * self.n_expert} bytes, "
                                 f"the experts section is {e_size}")
        self.name = a.experts_hi_type or "q6_k"
        self.ty, self.tid = C.hi_type(self.name)[:2]
        self.layers = C.parse_layer_spec(a.experts_hi, self.n_layers)
        self.blob = C.hi_blob_bytes(self.name, self.h, self.ff)
        self.ck = C.Checkpoint(a.checkpoint)
        tc = self.ck.text
        for key, want in (("hidden_size", self.h), ("moe_intermediate_size", self.ff), ("num_experts", self.n_expert),
                          ("num_hidden_layers", self.n_layers)):
            if str(tc.get(key)) != str(want):
                raise S.ConvertError(f"{self.ck.dir / 'config.json'}: {key} is {tc.get(key)}, {src} has {want}")
        shapes = C.expert_shapes(self.h, self.ff)
        self.entries, kinds = {}, set()
        for l in self.layers:
            layer = C.expert_source_layer(self.ck, l, self.n_expert, shapes)
            if layer is None:
                raise S.ConvertError(f"{self.ck.dir}: layer {l}'s routed experts are not BF16, F16 or block-FP8 "
                                     "values (NVFP4, or their shard is absent); --experts-hi rounds values")
            self.entries[l] = [[ex[r] for r in C.EXPERT_ROLES] for ex in layer]
            kinds |= {ex[r][0] for ex in layer for r in C.EXPERT_ROLES}
        self.form = "+".join(sorted({"bf16": "bf16", "f16": "f16", "fp8b": "fp8"}[k] for k in kinds))
        self.new, at = [], 0
        for l, gt, dt, _, blob, ut in self.old:
            row = (l, self.tid, self.tid, at, self.blob, self.tid) if l in self.layers else (l, gt, dt, at, blob, ut)
            self.new.append(row)
            at += row[4] * self.n_expert
        self.total = at
        self.layout = layout_text(self.version, self.n_expert, self.new)

    def jobs(self, l: int):
        _, gt, dt, off, blob, ut = self.old[l]
        for s in range(0, self.n_expert, SPLICE_GROUP):
            n = min(SPLICE_GROUP, self.n_expert - s)
            yield "hi", l, (self.entries[l][s:s + n], n, self.name,
                            (str(self.src), self.e_off + off + s * blob, gt, dt, ut, self.h, self.ff, blob))


def expert_chunks(plan: Plan, pool, depth: int, report: dict):
    """The new experts section: PACK's blobs for every layer not spliced (read in COPY_CHUNK pieces), the rounded ones
    for the others.  `report[layer]` gets the spliced layers' sums: x^2, the new rounding's error^2, PACK's copy's error^2
    (or None when PACK's type is not decoded here), and the worst matrix's relative distance from PACK's copy."""
    with open(plan.src, "rb") as f:
        for l, gt, dt, off, blob, ut in plan.old:
            if l not in plan.layers:
                f.seek(plan.e_off + off)
                left = blob * plan.n_expert
                while left > 0:
                    b = f.read(min(COPY_CHUNK, left))
                    if not b:
                        raise S.ConvertError(f"{plan.src}: short read in layer {l}'s experts")
                    left -= len(b)
                    yield b
                continue
            acc = report[l] = {"x2": 0.0, "q2": 0.0, "b2": 0.0, "worst": 0.0, "compared": True, "at": None}
            e0 = 0
            for r in S.bounded_imap(pool, C._layer_job, plan.jobs(l), depth):
                if isinstance(r, str):
                    raise S.ConvertError(f"layer {l}: {r}")
                _, (data, stats) = r
                for i, (x2, q2, b2) in enumerate(stats):
                    acc["x2"] += x2
                    acc["q2"] += q2
                    if b2 < 0:
                        acc["compared"] = False
                        continue
                    acc["b2"] += b2
                    rel = float(np.sqrt(b2 / x2)) if x2 > 0 else 0.0
                    if rel > acc["worst"]:
                        acc["worst"], acc["at"] = rel, (e0 + i // 3, C.EXPERT_ROLES[i % 3])
                    if rel > C.HI_SPLICE_MISMATCH:
                        raise S.ConvertError(
                            f"layer {l} expert {e0 + i // 3} {C.EXPERT_ROLES[i % 3]}: the checkpoint's values are "
                            f"{rel:.3f} (relative RMS) from {plan.src.name}'s {layer_name(gt, dt, ut)} copy, more than "
                            f"{C.HI_SPLICE_MISMATCH}: not this model's checkpoint, or its experts in another order; "
                            "nothing written")
                e0 += len(stats) // 3
                yield data


def summary(plan: Plan, report: dict) -> list[str]:
    old_total = sum(r[4] for r in plan.old) * plan.n_expert
    d = plan.total - old_total
    lines = [f"spliced layers {', '.join(map(str, plan.layers))}: {plan.ty} from {plan.ck.dir.name} ({plan.form})"]
    for l in plan.layers:
        r, (_, gt, dt, _, blob, ut) = report[l], plan.old[l]
        worst = f", worst matrix {r['worst']:.4f} rel. RMS (expert {r['at'][0]} {r['at'][1]})" if r["at"] else ""
        base = (f"{plan.src.name}'s {layer_name(gt, dt, ut)} copy {C.snr_db(r['x2'], r['b2'])} dB{worst}"
                if r["compared"] else f"{plan.src.name}'s {layer_name(gt, dt, ut)} copy not compared (not decoded here)")
        lines.append(f"  layer {l:3d}: {plan.ty} SNR {C.snr_db(r['x2'], r['q2'])} dB against the checkpoint; {base}")
    lines.append(f"experts section: {old_total / MIB:.1f} MiB -> {plan.total / MIB:.1f} MiB "
                 f"({d / MIB:+.1f} MiB, {100.0 * d / old_total:+.2f}%)")
    for (gt, dt, ut, blob) in sorted({(r[1], r[2], r[5], r[4]) for l, r in enumerate(plan.old) if l in plan.layers}):
        lines.append(f"per expert: {layer_name(gt, dt, ut)} {blob / MIB:.3f} MiB -> {plan.ty} {plan.blob / MIB:.3f} MiB "
                     f"({(plan.blob - blob) / MIB:+.3f} MiB, {100.0 * (plan.blob - blob) / blob:+.1f}%); one spliced "
                     f"layer's {plan.n_expert} experts {plan.n_expert * (plan.blob - blob) / MIB:+.1f} MiB in VRAM or RAM")
    old_max, new_max = max(r[4] for r in plan.old), max(r[4] for r in plan.new)
    al = lambda b: (b + 255) // 256 * 256
    lines.append(f"largest blob (the engine's staging, fetch-scratch and peer-cache slot size): {al(old_max) / MIB:.3f} "
                 f"-> {al(new_max) / MIB:.3f} MiB ({100.0 * (al(new_max) - al(old_max)) / al(old_max):+.1f}% per slot)")
    return lines


def build(a, Job, fingerprint, die) -> None:
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if out.exists() and out.resolve() == src.resolve():
        die("--out must not be the --splice pack: it is read while the new one is written")
    try:
        plan = Plan(a, src)
    except (S.ConvertError, UnicodeDecodeError, ValueError) as e:
        die(str(e))
    print(f"splicing {len(plan.layers)} layer(s) of {plan.n_layers} as {plan.ty} from {plan.ck.dir} ({plan.form}); "
          f"the other {plan.n_layers - len(plan.layers)} layers' experts and every other section are copied from {src}",
          flush=True)
    meta = plan.meta
    report = {}
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for sec in plan.base.names():
                if sec == "meta":
                    continue
                off, size = plan.base.section(sec)
                if sec == "experts":
                    job.chunks(sec, expert_chunks(plan, pool, max(2, 2 * a.workers), report))
                    if w.entries[-1][2] != plan.total:
                        raise S.ConvertError(f"experts: wrote {w.entries[-1][2]} bytes, the layout makes {plan.total}")
                elif sec == "experts.layout":
                    job.bytes(sec, plan.layout)
                else:
                    job.file(sec, src, off, size)
                    if w.entries[-1][3] != plan.base.sections[sec][2]:
                        raise S.ConvertError(f"section {sec}: the copy's SHA-256 differs from {src}'s")
            prev = meta.get("experts_hi") or {}
            layers = {str(k): v for k, v in (prev.get("layers") or {}).items()}
            layers.update({str(l): plan.ty for l in plan.layers})
            layers = dict(sorted(layers.items(), key=lambda kv: int(kv[0])))
            meta["experts_hi"] = {
                **{k: v for k, v in prev.items() if k not in ("layers", "method", "splices")},
                "layers": layers,
                "method": {t: C.HI_METHOD[t] for t in sorted(set(layers.values()))},
                "splices": list(prev.get("splices") or []) + [{
                    "layers": plan.layers, "type": plan.ty, "tool": "tools/convert/convert.py --splice --experts-hi",
                    "source": {"dir": plan.ck.dir.name, "form": plan.form,
                               "config_sha256": hashlib.sha256((plan.ck.dir / "config.json").read_bytes()).hexdigest()},
                    "base": {"path": src.name, "size": src.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src),
                             "layers": {str(l): layer_name(*(plan.old[l][i] for i in (1, 2, 5))) for l in plan.layers}},
                    "snr_db": {str(l): C.snr_db(report[l]["x2"], report[l]["q2"]) for l in plan.layers},
                    "base_snr_db": {str(l): C.snr_db(report[l]["x2"], report[l]["b2"]) if report[l]["compared"] else None
                                    for l in plan.layers},
                    "copied": [n for n in plan.base.names() if n not in ("experts", "experts.layout", "meta")]}]}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    for line in summary(plan, report):
        print(line, flush=True)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
