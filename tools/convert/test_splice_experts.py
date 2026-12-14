"""--experts-hi (routed-expert layers as Q6_K or Q8_0 in a Qwen4-MoE pack) and --splice PACK --experts-hi (those layers
rounded again into a built pack from a BF16, F16 or block-FP8 checkpoint, every other byte kept), on the tiny Qwen4-MoE
geometry of testdata/qwen4moe_tiny.json with 256-wide experts (Q6_K rows are whole 256-value blocks).

    python3 -m pytest tools/convert/test_splice_experts.py -s      (-s prints the SNRs measured)"""
import copy
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checkpoint as C  # noqa: E402
import ggufq  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import HEADER, HEADER_BYTES, SECTION_ALIGN, ModelFile  # noqa: E402
from test_checkpoint import bf16, write_safetensors  # noqa: E402
from test_checkpoint_qwen4moe import FIXTURE, PREFIX, build, tokenizer_files  # noqa: E402

VARIANT = "hi"
ROLES = ("gate_proj", "up_proj", "down_proj")
GGML = {14: (256, 210), 8: (32, 34)}          # values per block, bytes per block (ggml-common.h)


def setup_variant():
    cfg = copy.deepcopy(FIXTURE["base"])
    cfg["config"].get("text_config", cfg["config"])["moe_intermediate_size"] = 256
    FIXTURE[VARIANT] = cfg


def convert(*args, ok=True):
    run = subprocess.run([sys.executable, str(HERE / "convert.py"), *map(str, args), "--workers", "2"],
                         capture_output=True, text=True)
    if ok and run.returncode != 0:
        raise AssertionError(run.stderr + run.stdout)
    return run


def native_blob(gt: int, dt: int, h: int, ff: int) -> int:
    """native_fmt's blob size (src/kernels/cpu/native_expert.cpp), written out here on its own."""
    if gt == dt == 40:
        return 2 * ff * (h // 64 * 36) + h * (ff // 64 * 36) + 16
    (gb, gs), (db, ds) = GGML[gt], GGML[dt]
    assert h % gb == 0 and ff % db == 0
    return 2 * ff * (h // gb * gs) + h * (ff // db * ds)


def engine_layout(text: str, n_layers: int, h: int, ff: int, section_bytes: int):
    """expert_layout_load_text's checks: a known version, one well-formed line per layer, each blob the size of its
    formats, every layer present and contiguous, the total the experts section's size. Returns {layer: (gt, dt, off, blob)}."""
    version, n_expert, rows = None, None, {}
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("#"):
            m = re.match(r"# experts v(\d+)", line)
            if m:
                version = int(m.group(1))
                assert version <= 7, line
            m = re.search(r"\(n_expert (\d+)", line)
            if m:
                n_expert = int(m.group(1))
            continue
        f = [int(x) for x in line.split()]
        assert len(f) == (6 if version >= 7 else 5), line
        l, gt, dt, off, blob = f[:5]
        assert 0 <= l < n_layers and l not in rows, line
        assert blob == native_blob(gt, dt, h, ff), (line, native_blob(gt, dt, h, ff))
        rows[l] = (gt, dt, off, blob)
    at = 0
    for l in range(n_layers):
        assert rows[l][2] == at, (l, rows[l], at)
        at += rows[l][3] * n_expert
    assert at == section_bytes
    return rows, n_expert


def pack_checks(t: unittest.TestCase, path: Path):
    """What the engine's loader reads before anything else: the header's size, aligned sections, each hash."""
    mf = ModelFile(str(path))
    with open(path, "rb") as f:
        _, _, n, file_bytes, _ = HEADER.unpack_from(f.read(HEADER.size))
    t.assertEqual(file_bytes, path.stat().st_size)
    for name in mf.names():
        off, size = mf.section(name)
        t.assertEqual(off % SECTION_ALIGN, 0, name)
        t.assertGreaterEqual(off, HEADER_BYTES)
        t.assertTrue(mf.verify(name), name)
    return mf


def layer_bytes(mf: ModelFile, rows: dict, n_expert: int, l: int) -> bytes:
    off, _ = mf.section("experts")
    _, _, lo, blob = rows[l]
    return np.fromfile(mf.path, np.uint8, count=blob * n_expert, offset=off + lo).tobytes()


def hi_bytes(vals: dict, l: int, n_expert: int, name: str) -> bytes:
    q = S.q6_k if name == "q6_k" else S.q8_0
    return b"".join(q(vals[f"{PREFIX}layers.{l}.mlp.experts.{e}.{r}.weight"]) for e in range(n_expert) for r in ROLES)


def snr(mf: ModelFile, rows: dict, n_expert: int, l: int, vals: dict, h: int, ff: int) -> float:
    gt, dt, _, blob = rows[l]
    raw = np.frombuffer(layer_bytes(mf, rows, n_expert, l), np.uint8)
    x2 = e2 = 0.0
    for e in range(n_expert):
        got = C.blob_matrices(raw[e * blob:(e + 1) * blob], gt, dt, gt, h, ff)
        for r, g in zip(ROLES, got):
            x = vals[f"{PREFIX}layers.{l}.mlp.experts.{e}.{r}.weight"].astype(np.float64)
            x2 += float(np.sum(x * x))
            e2 += float(np.sum((g - x) ** 2))
    return 10 * np.log10(x2 / e2)


class LayerSpecTest(unittest.TestCase):
    def test_lists_and_ranges(self):
        self.assertEqual(C.parse_layer_spec("0,1,38,39", 40), [0, 1, 38, 39])
        self.assertEqual(C.parse_layer_spec("0-3,36-39", 40), [0, 1, 2, 3, 36, 37, 38, 39])
        self.assertEqual(C.parse_layer_spec(" 5 , 1-2, 2,5-5 ", 40), [1, 2, 5])     # repeats merged, any order
        self.assertEqual(C.parse_layer_spec("7", 8), [7])

    def test_bad_specs_are_refused(self):
        for text, msg in (("40", "does not exist"), ("38-40", "does not exist"), ("5-3", "backwards"),
                          ("a", "neither"), ("1-", "neither"), ("", "no layers"), ("1,,2", "empty"), ("-1", "neither")):
            with self.assertRaisesRegex(S.ConvertError, msg, msg=text):
                C.parse_layer_spec(text, 40)


class BlobSizeTest(unittest.TestCase):
    def test_qwen4_35b_a3b_sizes_follow_native_fmt(self):
        h, ff = 2048, 512
        self.assertEqual(C.hi_blob_bytes("q6_k", h, ff), native_blob(14, 14, h, ff))
        self.assertEqual(C.hi_blob_bytes("q8_0", h, ff), native_blob(8, 8, h, ff))
        self.assertEqual((native_blob(40, 40, h, ff), C.hi_blob_bytes("q6_k", h, ff), C.hi_blob_bytes("q8_0", h, ff)),
                         (1769488, 2580480, 3342336))

    def test_partial_blocks_are_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "256-value blocks"):
            C.hi_blob_bytes("q6_k", 256, 64)          # a down row of 64 values
        with self.assertRaisesRegex(S.ConvertError, "multiple of 256"):
            C.hi_blob_bytes("q8_0", 96, 64)


class DecodeTest(unittest.TestCase):
    def test_nvfp4_blocks_decode_to_code_times_scale(self):
        rng = np.random.default_rng(3)
        rows, cols = 6, 128
        codes = rng.integers(0, 256, (rows, cols // 2), np.uint8)
        sc = rng.integers(1, 0x7F, (rows, cols // 16), np.uint8)
        want = np.empty((rows, cols), np.float32)
        want[:, 0::2], want[:, 1::2] = C.E2M1[codes & 15], C.E2M1[codes >> 4]      # value 2i low nibble of byte i
        want *= np.repeat(C.E4M3[sc], 16, axis=1)
        np.testing.assert_array_equal(C.nvfp4_values(C.nvfp4_rows(codes, sc), rows, cols), want)

    def test_quantizer_snr_on_gaussian_weights(self):
        x = np.random.default_rng(1).standard_normal((512, 2048)).astype(np.float32)
        got = {}
        for name, tid in (("q6_k", 14), ("q8_0", 8)):
            back = ggufq.dequantize(np.frombuffer(C.hi_matrix(x, name), np.uint8), ggufq.GGMLQuantizationType(tid))
            got[name] = 10 * np.log10(np.sum(x.astype(np.float64) ** 2) / np.sum((back.reshape(x.shape) - x) ** 2))
        w = C.nvfp4_quantize(x)
        nv = C.nvfp4_values(C.nvfp4_rows(w[0], w[1]), *x.shape) * w[2]
        got["nvfp4"] = 10 * np.log10(np.sum(x.astype(np.float64) ** 2) / np.sum((nv - x) ** 2))
        print(f"\n[gaussian 512x2048] SNR dB: NVFP4 {got['nvfp4']:.2f}, Q6_K {got['q6_k']:.2f}, Q8_0 {got['q8_0']:.2f}")
        self.assertGreater(got["q6_k"], 33.0)
        self.assertGreater(got["q8_0"], 42.0)
        self.assertLess(got["nvfp4"], got["q6_k"] - 10)


class PackTest(unittest.TestCase):
    """Packs built once: BF16 and FP8 checkpoints of one model, their all-NVFP4 packs, and packs built with --experts-hi."""

    @classmethod
    def setUpClass(cls):
        setup_variant()
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.ck = {}
        for form in ("bf16", "fp8"):
            d = t / f"ck-{form}"
            d.mkdir()
            spec, vals = build(d, VARIANT, experts=form)
            tokenizer_files(d, spec.vocab)
            cls.ck[form] = (d, vals)
        cls.spec = spec
        cls.h, cls.ff, cls.L, cls.E = spec.hidden, spec.moe_ff, spec.layers, spec.experts
        cls.base = {f: t / f"base-{f}.basalt" for f in cls.ck}
        for f, p in cls.base.items():
            convert("--checkpoint", cls.ck[f][0], "--out", p)
        cls.fresh = {q: t / f"fresh-{q}.basalt" for q in ("q6_k", "q8_0")}
        for q, p in cls.fresh.items():
            convert("--checkpoint", cls.ck["bf16"][0], "--out", p, "--experts-hi", "0,3", "--experts-hi-type", q)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        FIXTURE.pop(VARIANT, None)

    def out(self, name: str) -> Path:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        return Path(d.name) / name

    def layout(self, mf: ModelFile):
        return engine_layout(mf.read("experts.layout").decode(), self.L, self.h, self.ff, mf.section("experts")[1])

    # ---------------------------------------------------------------- --checkpoint DIR --experts-hi
    def test_conversion_with_hi_layers(self):
        plain = pack_checks(self, self.base["bf16"])
        p_rows, _ = self.layout(plain)
        for q, tid in (("q6_k", 14), ("q8_0", 8)):
            mf = pack_checks(self, self.fresh[q])
            rows, n_expert = self.layout(mf)
            self.assertEqual(n_expert, self.E)
            self.assertTrue(mf.read("experts.layout").startswith(b"# experts v6: "))
            self.assertEqual({l: rows[l][:2] for l in rows}, {0: (tid, tid), 1: (40, 40), 2: (40, 40), 3: (tid, tid)})
            self.assertEqual(rows[1][3], native_blob(40, 40, self.h, self.ff))
            vals = self.ck["bf16"][1]
            for l in range(self.L):
                if l in (0, 3):
                    self.assertEqual(layer_bytes(mf, rows, self.E, l), hi_bytes(vals, l, self.E, q), (q, l))
                    s = snr(mf, rows, self.E, l, vals, self.h, self.ff)
                    print(f"\n[--experts-hi {q}] layer {l}: SNR {s:.2f} dB")
                    self.assertGreater(s, 30.0 if q == "q6_k" else 40.0)
                else:      # the NVFP4 layers are the plain conversion's bytes
                    self.assertEqual(layer_bytes(mf, rows, self.E, l), layer_bytes(plain, p_rows, self.E, l), (q, l))
            rec = json.loads(mf.read("meta"))["experts_hi"]
            ty = {"q6_k": "Q6_K", "q8_0": "Q8_0"}[q]
            self.assertEqual(rec["layers"], {"0": ty, "3": ty})
            self.assertEqual(rec["source"], "bf16")
            self.assertGreater(rec["snr_db"]["0"], 30.0)
            for name in mf.names():     # nothing else differs from the plain conversion
                if name not in ("experts", "experts.layout", "meta"):
                    self.assertEqual(mf.sections[name][2], plain.sections[name][2], name)

    def test_conversion_refusals(self):
        run = convert("--checkpoint", self.ck["bf16"][0], "--out", self.out("x.basalt"), "--experts-hi", "4", ok=False)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("layer 4 does not exist", run.stderr)
        run = convert("--checkpoint", self.ck["bf16"][0], "--out", self.out("x.basalt"), "--experts-hi-type", "q8_0", ok=False)
        self.assertIn("--experts-hi-type goes with --experts-hi", run.stderr)

    def test_q6_k_needs_whole_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "base", experts="bf16")         # 64-wide experts
            tokenizer_files(d, spec.vocab)
            run = convert("--checkpoint", d, "--out", Path(tmp) / "x.basalt", "--experts-hi", "1", ok=False)
            self.assertIn("whole 256-value blocks", run.stderr)

    # ---------------------------------------------------------------- --splice PACK --experts-hi
    def splice(self, base: Path, ck: Path, layers: str, q: str | None, name: str, ok=True):
        out = self.out(name)
        args = ["--splice", base, "--experts-hi", layers, "--checkpoint", ck, "--out", out]
        run = convert(*args, *(["--experts-hi-type", q] if q else []), ok=ok)
        return out, run

    def check_splice(self, base: Path, out: Path, layers: list, tid: int, vals: dict, label: str):
        b, s = pack_checks(self, base), pack_checks(self, out)
        self.assertEqual(s.names(), [n for n in b.names() if n != "meta"] + ["meta"])     # meta is written last
        for name in b.names():
            if name not in ("experts", "experts.layout", "meta"):
                self.assertEqual(s.sections[name][2], b.sections[name][2], name)
                self.assertEqual(s.read(name), b.read(name), name)
        b_rows, _ = self.layout(b)
        s_rows, _ = self.layout(s)
        for l in range(self.L):
            if l in layers:
                self.assertEqual(s_rows[l][:2], (tid, tid))
                self.assertEqual(layer_bytes(s, s_rows, self.E, l),
                                 hi_bytes(vals, l, self.E, "q6_k" if tid == 14 else "q8_0"), (label, l))
                db = snr(s, s_rows, self.E, l, vals, self.h, self.ff)
                db0 = snr(b, b_rows, self.E, l, vals, self.h, self.ff)
                print(f"\n[splice {label}] layer {l}: {'Q6_K' if tid == 14 else 'Q8_0'} SNR {db:.2f} dB "
                      f"(the base's {'NVFP4' if b_rows[l][0] == 40 else b_rows[l][0]} copy {db0:.2f} dB)")
                self.assertGreater(db, 30.0 if tid == 14 else 40.0)
            else:
                self.assertEqual(s_rows[l][:2], b_rows[l][:2])
                self.assertEqual(layer_bytes(s, s_rows, self.E, l), layer_bytes(b, b_rows, self.E, l), (label, l))
        mb, ms = json.loads(b.read("meta")), json.loads(s.read("meta"))
        self.assertEqual({k: v for k, v in ms.items() if k != "experts_hi"},
                         {k: v for k, v in mb.items() if k != "experts_hi"})
        return s, ms["experts_hi"]

    def test_splice_from_bf16_equals_the_fresh_conversion(self):
        d, vals = self.ck["bf16"]
        for q, tid in (("q6_k", 14), ("q8_0", 8)):
            out, run = self.splice(self.base["bf16"], d, "3,0", q, f"s-{q}.basalt")
            self.assertIn("spliced layers 0, 3", run.stdout)
            self.assertIn("experts section:", run.stdout)
            s, rec = self.check_splice(self.base["bf16"], out, [0, 3], tid, vals, f"bf16 {q}")
            fresh = ModelFile(str(self.fresh[q]))
            self.assertEqual(s.read("experts.layout"), fresh.read("experts.layout"))
            self.assertEqual(s.sections["experts"][2], fresh.sections["experts"][2])     # bit for bit
            self.assertEqual(rec["layers"], {"0": rec["splices"][0]["type"], "3": rec["splices"][0]["type"]})
            sp = rec["splices"][0]
            self.assertEqual((sp["layers"], sp["source"]["form"], sp["base"]["path"]), ([0, 3], "bf16", "base-bf16.basalt"))
            self.assertEqual(sp["base"]["layers"], {"0": "NVFP4", "3": "NVFP4"})
            self.assertGreater(sp["snr_db"]["0"], sp["base_snr_db"]["0"] + 10)
            self.assertNotIn("experts", sp["copied"])

    def test_splice_from_block_fp8(self):
        d, vals = self.ck["fp8"]
        for q, tid in (("q6_k", 14), ("q8_0", 8)):
            out, run = self.splice(self.base["fp8"], d, "1-2", q, f"f-{q}.basalt")
            _, rec = self.check_splice(self.base["fp8"], out, [1, 2], tid, vals, f"fp8 {q}")
            self.assertEqual(rec["splices"][0]["source"]["form"], "fp8")

    def test_rhyolite_and_basalt_pack_names_convert_and_splice_the_same(self):
        """A pack is read by its header, not its name: .rhyolite (the default name) and .basalt (the older one) convert
        and splice to the same sections, and either name splices into the other."""
        d, vals = self.ck["bf16"]
        base = self.out("base-bf16.rhyolite")
        convert("--checkpoint", d, "--out", base)
        r, b = pack_checks(self, base), pack_checks(self, self.base["bf16"])
        self.assertEqual(r.names(), b.names())
        for name in b.names():
            if name != "meta":
                self.assertEqual(r.sections[name][2], b.sections[name][2], name)
        fresh = ModelFile(str(self.fresh["q6_k"]))
        for src, name in ((base, "r-from-r.rhyolite"), (self.base["bf16"], "r-from-b.rhyolite"), (base, "b-from-r.basalt")):
            out, _ = self.splice(src, d, "3,0", "q6_k", name)
            s, rec = self.check_splice(src, out, [0, 3], 14, vals, name)
            self.assertEqual(s.read("experts.layout"), fresh.read("experts.layout"), name)
            self.assertEqual(s.sections["experts"][2], fresh.sections["experts"][2], name)     # bit for bit
            self.assertEqual(rec["splices"][0]["base"]["path"], src.name, name)

    def test_splice_from_fp8_with_bf16_scales_and_from_fused_bf16(self):
        with tempfile.TemporaryDirectory() as tmp:
            for form in ("fp8bf16", "fused"):
                d = Path(tmp) / form
                d.mkdir()
                _, vals = build(d, VARIANT, experts=form)
                if form == "fused":
                    vals = self.ck["bf16"][1]                     # the same seed: the per-expert checkpoint's values
                base = self.base["bf16"]
                if form == "fp8bf16":                              # a base of the same values
                    tokenizer_files(d, self.spec.vocab)
                    base = Path(tmp) / "base-fp8bf16.basalt"
                    convert("--checkpoint", d, "--out", base)
                out, _ = self.splice(base, d, "2", None, f"{form}.basalt")
                self.check_splice(base, out, [2], 14, vals, form)

    def test_splice_from_a_partial_f16_checkpoint(self):
        """A source holding only the spliced layer's experts (the other shards not downloaded), in F16."""
        _, vals = self.ck["bf16"]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            tens = {}
            for e in range(self.E):
                for r in ROLES:
                    n = f"{PREFIX}layers.1.mlp.experts.{e}.{r}.weight"
                    tens[n] = ("F16", vals[n].shape, vals[n].astype("<f2").tobytes())
            write_safetensors(d / "model-00002-of-00009.safetensors", tens)
            (d / "config.json").write_text((self.ck["bf16"][0] / "config.json").read_text())
            out, run = self.splice(self.base["bf16"], d, "1", "q8_0", "partial.basalt")
            _, rec = self.check_splice(self.base["bf16"], out, [1], 8, vals, "partial f16 q8_0")
            self.assertEqual(rec["splices"][0]["source"]["form"], "f16")
            _, run = self.splice(self.base["bf16"], d, "2", "q8_0", "absent.basalt", ok=False)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("layer 2's routed experts are not BF16, F16 or block-FP8", run.stderr)

    def test_splice_again_merges_the_record(self):
        d, vals = self.ck["bf16"]
        first, _ = self.splice(self.base["bf16"], d, "0,3", "q6_k", "first.basalt")
        second, _ = self.splice(first, d, "3", "q8_0", "second.basalt")
        s, rec = self.check_splice(first, second, [3], 8, vals, "q6_k pack, layer 3 to q8_0")
        rows, _ = self.layout(s)
        self.assertEqual((rows[0][0], rows[3][0]), (14, 8))
        self.assertEqual(rec["layers"], {"0": "Q6_K", "3": "Q8_0"})
        self.assertEqual(set(rec["method"]), {"Q6_K", "Q8_0"})
        self.assertEqual([x["type"] for x in rec["splices"]], ["Q6_K", "Q8_0"])
        self.assertEqual(rec["splices"][1]["base"]["layers"], {"3": "Q6_K"})

    def test_another_models_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "other"
            d.mkdir()
            build(d, VARIANT, seed=7, experts="bf16")
            out, run = self.splice(self.base["bf16"], d, "2", None, "x.basalt", ok=False)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("not this model's checkpoint", run.stderr)
            self.assertFalse(out.exists())
            self.assertFalse(list(out.parent.glob(".*partial")))

    def test_splice_refusals(self):
        d, _ = self.ck["bf16"]
        _, run = self.splice(self.base["bf16"], d, "0-4", None, "x.basalt", ok=False)
        self.assertIn("layer 4 does not exist", run.stderr)
        run = convert("--splice", self.base["bf16"], "--experts-hi", "1", "--checkpoint", d, "--out",
                      self.out("y.basalt"), "--ple-q", "q8_0", ok=False)
        self.assertIn("--splice with --experts-hi takes", run.stderr)
        with tempfile.TemporaryDirectory() as tmp:     # an NVFP4 checkpoint holds no values to round
            n = Path(tmp) / "nv"
            n.mkdir()
            build(n, VARIANT)
            _, run = self.splice(self.base["bf16"], n, "1", None, "z.basalt", ok=False)
            self.assertIn("not BF16, F16 or block-FP8", run.stderr)


if __name__ == "__main__":
    unittest.main()
