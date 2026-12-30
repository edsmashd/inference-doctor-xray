#!/usr/bin/env python3
"""phase1_model_xray.py — Zero-Dependency Binary GGUF Forensics & Model X-Ray (Phase 1).

Reads any GGUF v2/v3 file header directly using Python stdlib (`struct`) with zero
external packages. Extracts true parameter count, exact quantization byte breakdown,
SWA vs Global layer counts, logit softcap, RoPE base, token_embd/output head layout,
uniform vs mixed quantization diagnostics, and joins against `silicon_truth.json`
when present to emit exact DRAM lower-bound step times.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple


# GGML type ID -> (name, block_size, type_size_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

# Pure weight-bit payload bpw per GGML quant type (excludes block scales/dmins/headers/padding).
# Used to measure repack_overhead_pct for lossless load-time warp-repack triggers (>= 8.0%).
GGML_NOMINAL_PAYLOAD_BPW: Dict[str, float] = {
    "Q2_K": 2.0,
    "Q3_K": 3.0,
    "Q4_0": 4.0,
    "Q4_1": 4.0,
    "Q4_K": 4.0,
    "IQ4_NL": 4.0,
    "IQ4_XS": 4.0,
    "MXFP4": 4.0,
    "Q5_0": 5.0,
    "Q5_1": 5.0,
    "Q5_K": 5.0,
    "Q6_K": 6.0,
    "Q8_0": 8.0,
    "Q8_1": 8.0,
    "Q8_K": 8.0,
    "IQ2_XXS": 2.0,
    "IQ2_XS": 2.0,
    "IQ2_S": 2.0,
    "IQ3_XXS": 3.0,
    "IQ3_S": 3.0,
    "IQ1_S": 1.0,
    "IQ1_M": 1.0,
    "F16": 16.0,
    "BF16": 16.0,
    "F32": 32.0,
    "F64": 64.0,
    "I8": 8.0,
    "I16": 16.0,
    "I32": 32.0,
    "I64": 64.0,
}

VERIFY_FLOOR_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 48, 64)

# GGUF metadata value type IDs
GGUF_TYPE_SCALAR = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading {n} bytes (got {len(buf)})")
    return buf


def _read_str(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _read_value(f: BinaryIO, vtype: int, keep_large_arrays: bool = False) -> Any:
    if vtype in GGUF_TYPE_SCALAR:
        fmt = GGUF_TYPE_SCALAR[vtype]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
    if vtype == 8:  # STRING
        return _read_str(f)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in GGUF_TYPE_SCALAR:
            fmt = GGUF_TYPE_SCALAR[elem_type]
            elem_size = struct.calcsize(fmt)
            total_bytes = elem_size * count
            if count > 256 and not keep_large_arrays:
                f.seek(total_bytes, 1)
                return {"_array_skipped": True, "elem_type": elem_type, "count": count}
            raw = _read_exact(f, total_bytes)
            return [struct.unpack_from(fmt, raw, i * elem_size)[0] for i in range(count)]
        if elem_type == 8:
            if count > 256 and not keep_large_arrays:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                    f.seek(slen, 1)
                return {"_array_skipped": True, "elem_type": "STRING", "count": count}
            return [_read_str(f) for _ in range(count)]
        vals = []
        for _ in range(count):
            vals.append(_read_value(f, elem_type, keep_large_arrays=False))
        return vals
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def compute_tensor_bytes(dims: List[int], ggml_type: int) -> Tuple[int, int, str]:
    nelements = 1
    for d in dims:
        nelements *= d
    if ggml_type not in GGML_TYPES:
        print(f"[Phase 1 WARN] Unknown GGML type ID {ggml_type} — assuming 2 B/elem.", file=sys.stderr)
    tname, blck, tsize = GGML_TYPES.get(ggml_type, (f"TYPE_{ggml_type}", 1, 2))
    # GGML row-major layout pads dims[0] per row to blck
    if blck == 1 or not dims:
        nbytes = nelements * tsize
    else:
        row_elems = max(int(dims[0]), 1)
        n_rows = nelements // row_elems if nelements % row_elems == 0 else math.ceil(nelements / row_elems)
        nbytes = n_rows * math.ceil(row_elems / blck) * tsize
    return nelements, nbytes, tname


def parse_gguf_header(gguf_path: Path) -> Dict[str, Any]:
    """Parse GGUF header, metadata KV pairs, and all tensor descriptors."""
    with gguf_path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file (magic={magic!r}): {gguf_path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")

        metadata: Dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            keep = key.endswith("sliding_window_pattern") or key.endswith("head_count_kv")
            metadata[key] = _read_value(f, vtype, keep_large_arrays=keep)

        tensors = []
        for _ in range(tensor_count):
            tname = _read_str(f)
            (ndims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack(f"<{ndims}Q", _read_exact(f, 8 * ndims)))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
            nelem, nbytes, type_name = compute_tensor_bytes(dims, ggml_type)
            tensors.append(
                {
                    "name": tname,
                    "dims": dims,
                    "ggml_type": ggml_type,
                    "type_name": type_name,
                    "params": nelem,
                    "bytes": nbytes,
                    "offset": offset,
                }
            )

    # Prefix SHA-256 (first 4 MiB) for fast fingerprint
    h = hashlib.sha256()
    with gguf_path.open("rb") as f:
        h.update(f.read(4 * 1024 * 1024))

    return {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "metadata": metadata,
        "tensors": tensors,
        "sha256_prefix": h.hexdigest()[:16],
    }


def _meta_get(meta: Dict[str, Any], arch: str, suffix: str, default: Any = 0) -> Any:
    return meta.get(f"{arch}.{suffix}", default)


def analyze_gguf(
    gguf_path: Path,
    silicon_truth_path: Optional[Path] = None,
) -> Dict[str, Any]:
    parsed = parse_gguf_header(gguf_path)
    meta = parsed["metadata"]
    tensors = parsed["tensors"]
    arch = str(meta.get("general.architecture", "unknown"))

    block_count = int(_meta_get(meta, arch, "block_count", 0))
    embd = int(_meta_get(meta, arch, "embedding_length", 0))
    ffn = int(_meta_get(meta, arch, "feed_forward_length", 0))
    n_head = int(_meta_get(meta, arch, "attention.head_count", 0))
    n_head_kv_raw = _meta_get(meta, arch, "attention.head_count_kv", n_head)
    if isinstance(n_head_kv_raw, list) and n_head_kv_raw:
        n_head_kv = int(n_head_kv_raw[0])
        n_head_kv_max = int(max(n_head_kv_raw))
    else:
        n_head_kv = int(n_head_kv_raw or 0)
        n_head_kv_max = n_head_kv
    head_dim_default = (embd // n_head) if n_head > 0 else 0
    key_length = int(_meta_get(meta, arch, "attention.key_length", head_dim_default) or head_dim_default)
    value_length = int(_meta_get(meta, arch, "attention.value_length", key_length) or key_length)
    norm_eps = float(_meta_get(meta, arch, "attention.layer_norm_rms_epsilon", 0.0) or 0.0)
    attn_softcap = float(_meta_get(meta, arch, "attention.logit_softcapping", 0.0) or 0.0)
    rope_scaling_type = str(_meta_get(meta, arch, "rope.scaling.type", "none") or "none")
    ctx_len = int(_meta_get(meta, arch, "context_length", 0))
    swa_win = int(_meta_get(meta, arch, "attention.sliding_window", 0))
    softcap = float(_meta_get(meta, arch, "final_logit_softcapping", 0.0) or 0.0)
    rope_base = float(_meta_get(meta, arch, "rope.freq_base", 0.0) or 0.0)
    expert_count = int(_meta_get(meta, arch, "expert_count", 0) or 0)
    expert_used = int(_meta_get(meta, arch, "expert_used_count", 0) or 0)

    # SWA vs Global schedule
    swa_pattern = _meta_get(meta, arch, "attention.sliding_window_pattern", None)
    if isinstance(swa_pattern, list):
        swa_layers = sum(1 for v in swa_pattern if bool(v))
        global_layers = len(swa_pattern) - swa_layers
    elif isinstance(swa_pattern, int) and swa_pattern > 0 and block_count > 0:
        global_layers = block_count // swa_pattern
        swa_layers = block_count - global_layers
    else:
        swa_layers = 0
        global_layers = block_count

    # Vocab size from tokenizer or token_embd tensor
    tok_list = meta.get("tokenizer.ggml.tokens")
    vocab_size = 0
    if isinstance(tok_list, dict) and "count" in tok_list:
        vocab_size = int(tok_list["count"])
    elif isinstance(tok_list, list):
        vocab_size = len(tok_list)

    total_params = 0
    total_bytes = 0
    token_embd_bytes = 0
    token_embd_type = "NONE"
    output_head_bytes = 0
    output_head_type = "TIED"
    quant_hist: Dict[str, Dict[str, Any]] = {}
    matrix_quant_types: Dict[str, int] = {}

    for t in tensors:
        p = int(t["params"])
        b = int(t["bytes"])
        tn = str(t["type_name"])
        total_params += p
        total_bytes += b

        bucket = quant_hist.setdefault(tn, {"tensors": 0, "params": 0, "bytes": 0, "pct_bytes": 0.0})
        bucket["tensors"] += 1
        bucket["params"] += p
        bucket["bytes"] += b

        name = str(t["name"])
        if name == "token_embd.weight":
            token_embd_bytes = b
            token_embd_type = tn
            if vocab_size == 0 and len(t["dims"]) >= 2:
                vocab_size = int(t["dims"][-1])
        elif name == "output.weight":
            output_head_bytes = b
            output_head_type = tn
        elif name.startswith("blk.") and name.endswith(".weight") and len(t["dims"]) >= 2:
            matrix_quant_types[tn] = matrix_quant_types.get(tn, 0) + b

    for bucket in quant_hist.values():
        bucket["pct_bytes"] = round((bucket["bytes"] / total_bytes) * 100.0, 2) if total_bytes else 0.0

    # Active bytes (decode B=1) & exact active params (prefill excludes token_embd AND output.weight!):
    # Explicitly exclude always-active shared experts & router gates from routed-expert scaling.
    def _is_routed_expert_tensor(name: str) -> bool:
        lo = name.lower()
        if any(s in lo for s in ("shexp", "shared_expert", "shared", "gate_inp", "router")):
            return False
        return "_exps." in lo or ".experts." in lo or "exps" in lo

    tie_embd = output_head_bytes == 0
    token_embd_params = sum(int(t["params"]) for t in tensors if str(t["name"]) == "token_embd.weight")
    output_head_params = sum(int(t["params"]) for t in tensors if str(t["name"]) == "output.weight")
    routed_expert_bytes_b1 = 0
    payload_active_bytes_b1 = 0.0
    if expert_count > 0 and expert_used > 0:
        routed_bytes = sum(int(t["bytes"]) for t in tensors if _is_routed_expert_tensor(str(t["name"])))
        routed_params = sum(int(t["params"]) for t in tensors if _is_routed_expert_tensor(str(t["name"])))
        non_expert_bytes = total_bytes - routed_bytes - (0 if tie_embd else token_embd_bytes)
        non_expert_params_prefill = total_params - routed_params - token_embd_params - output_head_params
        ratio = expert_used / expert_count
        routed_expert_bytes_b1 = int(routed_bytes * ratio)
        active_bytes = int(non_expert_bytes + routed_expert_bytes_b1)
        active_params_prefill = int(non_expert_params_prefill + routed_params * ratio)
        for t in tensors:
            nm = str(t["name"])
            if nm == "token_embd.weight" and not tie_embd:
                continue
            tn = str(t["type_name"])
            p = int(t["params"])
            b = int(t["bytes"])
            nom_bpw = GGML_NOMINAL_PAYLOAD_BPW.get(tn, (b * 8.0 / p) if p > 0 else 16.0)
            p_bytes = (p * nom_bpw) / 8.0
            payload_active_bytes_b1 += p_bytes * (ratio if _is_routed_expert_tensor(nm) else 1.0)
    else:
        active_bytes = total_bytes - (0 if tie_embd else token_embd_bytes)
        active_params_prefill = total_params - token_embd_params - output_head_params
        for t in tensors:
            nm = str(t["name"])
            if nm == "token_embd.weight" and not tie_embd:
                continue
            tn = str(t["type_name"])
            p = int(t["params"])
            b = int(t["bytes"])
            nom_bpw = GGML_NOMINAL_PAYLOAD_BPW.get(tn, (b * 8.0 / p) if p > 0 else 16.0)
            payload_active_bytes_b1 += (p * nom_bpw) / 8.0

    payload_active_bytes_b1_int = max(1, int(round(payload_active_bytes_b1)))
    repack_overhead_pct = round(
        max(0.0, (active_bytes - payload_active_bytes_b1_int) / max(active_bytes, 1)) * 100.0, 2
    )
    repack_recommended = repack_overhead_pct >= 8.0

    effective_bpw = round((total_bytes * 8.0) / total_params, 3) if total_params else 0.0

    # Uniform quant diagnostic on 2D block weights
    dom_matrix_type = max(matrix_quant_types.items(), key=lambda kv: kv[1])[0] if matrix_quant_types else "NONE"
    dom_pct = (
        (matrix_quant_types[dom_matrix_type] / sum(matrix_quant_types.values())) * 100.0
        if matrix_quant_types
        else 0.0
    )
    uniform_quant = dom_pct >= 95.0
    mixed_warn = (
        f"Uniform block quant: {dom_matrix_type} ({dom_pct:.1f}% of 2D block bytes)."
        if uniform_quant
        else f"Mixed block quant detected: dominant {dom_matrix_type} is {dom_pct:.1f}% across {len(matrix_quant_types)} types."
    )

    roofline_handoff: Dict[str, Any] = {}
    if silicon_truth_path is not None and silicon_truth_path.exists():
        st = json.loads(silicon_truth_path.read_text(encoding="utf-8"))
        bw_sust = float(st["memory"]["dram_sust_gbs"])
        if bw_sust > 0:
            active_gb = active_bytes / 1e9
            min_step_ms = (active_gb / bw_sust) * 1000.0
            verify_dram_floor_ms_by_b: Dict[str, float] = {}
            for b_sz in VERIFY_FLOOR_BATCH_SIZES:
                if expert_count > 0 and expert_used > 0 and routed_expert_bytes_b1 > 0 and b_sz > 1:
                    uniq = expert_count * (1.0 - (1.0 - expert_used / expert_count) ** b_sz)
                    exp_mult = max(1.0, uniq / expert_used)
                    b_bytes = (active_bytes - routed_expert_bytes_b1) + routed_expert_bytes_b1 * exp_mult
                else:
                    b_bytes = float(active_bytes)
                verify_dram_floor_ms_by_b[str(b_sz)] = round(((b_bytes / 1e9) / bw_sust) * 1000.0, 3)
            roofline_handoff = {
                "dram_min_step_ms": round(min_step_ms, 3),
                "dram_ceiling_tps_b1": round(1000.0 / min_step_ms, 2) if min_step_ms > 0 else 0.0,
                "repack_overhead_pct": repack_overhead_pct,
                "verify_dram_floor_ms_by_b": verify_dram_floor_ms_by_b,
                "silicon_truth_ref": str(silicon_truth_path),
            }

    return {
        "schema_version": "1.1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_path": str(gguf_path),
        "model_sha256_prefix": parsed["sha256_prefix"],
        "gguf_version": parsed["version"],
        "architecture": arch,
        "topology": {
            "block_count": max(block_count, 1),
            "embedding_length": max(embd, 1),
            "feed_forward_length": ffn,
            "attention_head_count": n_head,
            "attention_head_count_kv": n_head_kv,
            "attention_head_count_kv_max": n_head_kv_max,
            "key_length": key_length,
            "value_length": value_length,
            "norm_eps": norm_eps,
            "attn_logit_softcap": attn_softcap,
            "rope_scaling_type": rope_scaling_type,
            "vocab_size": vocab_size,
            "context_length": ctx_len,
            "sliding_window": swa_win,
            "swa_layer_count": swa_layers,
            "global_layer_count": global_layers,
            "logit_softcap": softcap,
            "rope_freq_base": rope_base,
            "tie_word_embeddings": tie_embd,
            "is_moe": expert_count > 0,
            "expert_count": expert_count,
            "expert_used_count": expert_used,
            "tensor_count": parsed["tensor_count"],
        },
        "footprint": {
            "total_params": max(total_params, 1),
            "total_bytes": max(total_bytes, 1),
            "total_gib": round(total_bytes / (1024**3), 3),
            "effective_bpw": effective_bpw,
            "active_bytes_per_token_est": max(active_bytes, 1),
            "active_bytes_decode_b1": max(active_bytes, 1),
            "payload_active_bytes_b1": payload_active_bytes_b1_int,
            "repack_overhead_pct": repack_overhead_pct,
            "repack_recommended": repack_recommended,
            "routed_expert_bytes_b1": routed_expert_bytes_b1,
            "active_params_prefill": max(active_params_prefill, 1),
            "active_gib_per_token_est": round(active_bytes / (1024**3), 3),
            "token_embd_bytes": token_embd_bytes,
            "token_embd_type": token_embd_type,
            "output_head_bytes": output_head_bytes,
            "output_head_type": output_head_type,
        },
        "quant_breakdown": quant_hist,
        "structural_probes": {
            "uniform_quant": uniform_quant,
            "mixed_quant_warning": mixed_warn,
        },
        "roofline_handoff": roofline_handoff,
    }


def render_model_dossier(xray: Dict[str, Any]) -> str:
    topo = xray["topology"]
    fp = xray["footprint"]
    sp = xray["structural_probes"]
    rf = xray.get("roofline_handoff", {})

    qrows = "\n".join(
        f"| `{qname}` | {d['tensors']} | {d['params']:,} | {d['bytes'] / (1024**3):.3f} GiB | {d['pct_bytes']:.2f}% |"
        for qname, d in sorted(xray["quant_breakdown"].items(), key=lambda kv: -kv[1]["bytes"])
    )
    roof_block = ""
    if rf:
        floor_rows = ""
        vmap = rf.get("verify_dram_floor_ms_by_b") or {}
        if vmap:
            floor_rows = (
                "\n| Verify Batch `B` | Zero-Overhead DRAM Floor (`ms/step`) |\n|---:|---:|\n"
                + "\n".join(f"| `{k}` | `{v:.3f} ms` |" for k, v in vmap.items())
                + "\n"
            )
        repack_note = (
            f"YES (`{fp.get('repack_overhead_pct', 0.0):.2f}%` >= 8.0% — consider lossless load-time warp repack!)"
            if fp.get("repack_recommended")
            else f"optional (`{fp.get('repack_overhead_pct', 0.0):.2f}%` < 8.0%)"
        )
        roof_block = (
            f"\n## 4. Hand-in-Glove DRAM Lower Bound\n"
            f"- **Active Weight Footprint / Token (`B=1`):** `{fp['active_gib_per_token_est']:.3f} GiB` "
            f"(payload `{fp.get('payload_active_bytes_b1', 0) / (1024**3):.3f} GiB`, repack overhead `{fp.get('repack_overhead_pct', 0.0):.2f}%` -> {repack_note})\n"
            f"- **Pure DRAM Minimum Step Time (`B=1`):** **`{rf['dram_min_step_ms']} ms`**\n"
            f"- **Pure DRAM `B=1` Ceiling (no speculation):** **`{rf['dram_ceiling_tps_b1']} tok/s`**\n"
            f"{floor_rows}"
        )

    return f"""# MODEL_XRAY_DOSSIER — Phase 1 Byte-Exact Weight Forensics

> Generated `{xray['timestamp_utc']}` from `{xray['model_path']}` (GGUF v{xray['gguf_version']}, prefix SHA `{xray['model_sha256_prefix']}`).

## 1. Exact Architecture & Topology
- **Architecture:** `{xray['architecture']}` | **MoE:** `{topo['is_moe']}` ({topo['expert_used_count']}/{topo['expert_count']} experts)
- **Layers:** `{topo['block_count']}` total (`{topo['swa_layer_count']}` SWA window `{topo['sliding_window']}` + `{topo['global_layer_count']}` Global)
- **Dimensions:** `d_model = {topo['embedding_length']}`, `d_ff = {topo['feed_forward_length']}`, `heads = {topo['attention_head_count']}Q / {topo['attention_head_count_kv']}KV`
- **Vocab / Context:** `vocab = {topo['vocab_size']:,}`, `context = {topo['context_length']:,}`, `tie_embd = {topo['tie_word_embeddings']}`
- **Numericals:** `logit_softcap = {topo['logit_softcap']}`, `rope_freq_base = {topo['rope_freq_base']}`

## 2. Weight Footprint & Quantization Forensics
- **True Parameters:** **`{fp['total_params']:,}`** (`{fp['total_params'] / 1e9:.3f}B`)
- **Total Weight Bytes:** **`{fp['total_gib']:.3f} GiB`** (`{fp['effective_bpw']} effective bpw`)
- **Embeddings / LM Head:** `token_embd = {fp['token_embd_type']}` (`{fp['token_embd_bytes'] / (1024**2):.1f} MiB`) | `output.weight = {fp['output_head_type']}` (`{fp['output_head_bytes'] / (1024**2):.1f} MiB`)
- **Uniformity Check:** {sp['mixed_quant_warning']}

| Quant Type | Tensors | Parameters | Size (GiB) | % of Bytes |
|---|---:|---:|---:|---:|
{qrows}
{roof_block}
"""


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1: Byte-exact GGUF header & weight forensics."
    )
    parser.add_argument("--gguf", type=Path, required=True, help="Path to target GGUF file")
    parser.add_argument("--workdir", type=Path, required=True, help="Hill-climb workspace directory")
    parser.add_argument("--silicon-truth", type=Path, default=None, help="Optional silicon_truth.json path")
    args = parser.parse_args(argv)

    if not args.gguf.exists():
        print(f"[Phase 1 FAIL] GGUF file not found: {args.gguf}", file=sys.stderr)
        return 2

    args.workdir.mkdir(parents=True, exist_ok=True)
    st_path = args.silicon_truth or (args.workdir / "silicon_truth.json")
    xray = analyze_gguf(args.gguf, silicon_truth_path=st_path if st_path.exists() else None)

    json_path = args.workdir / "model_xray.json"
    md_path = args.workdir / "MODEL_XRAY_DOSSIER.md"
    json_path.write_text(json.dumps(xray, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_model_dossier(xray), encoding="utf-8")

    print(
        f"[Phase 1 OK] Parsed {xray['topology']['tensor_count']} tensors "
        f"({xray['footprint']['total_params'] / 1e9:.3f}B params, {xray['footprint']['total_gib']:.3f} GiB, "
        f"{xray['footprint']['effective_bpw']} bpw) -> {json_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
