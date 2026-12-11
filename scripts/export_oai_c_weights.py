#!/usr/bin/env python3
"""Export trained PyTorch SSB channel estimation checkpoints to C99 headers and binary weight files."""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

NR_SSB_CE_BIN_MAGIC = 0x4543524E  # 'NRCE' little-endian
NR_SSB_CE_BIN_VERSION = 1

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ModelExportSpec:
    name: str
    ckpt_path: Path
    meta_path: Path | None
    out_stem: str
    model_type: int
    prefix: str
    init_macro: str
    expected_num_floats: int


SPECS: Tuple[ModelExportSpec, ...] = (
    ModelExportSpec(
        name="sp_sepmixer_v2_l1",
        ckpt_path=REPO_ROOT / "results/run_13_sp_sepmixer_v2_144re/sp_sepmixer_v2_l1/best.pt",
        meta_path=REPO_ROOT / "results/run_13_sp_sepmixer_v2_144re/sp_sepmixer_v2_l1/train_meta.json",
        out_stem="sp_sepmixer_v2_l1_weights",
        model_type=1,
        prefix="SP_V2_L1",
        init_macro="NR_W_SP_V2_L1_INIT",
        expected_num_floats=22452 + 8,
    ),
    ModelExportSpec(
        name="sp_sepmixer_v2_l2",
        ckpt_path=REPO_ROOT / "results/run_13_sp_sepmixer_v2_144re/sp_sepmixer_v2_l2/best.pt",
        meta_path=REPO_ROOT / "results/run_13_sp_sepmixer_v2_144re/sp_sepmixer_v2_l2/train_meta.json",
        out_stem="sp_sepmixer_v2_l2_weights",
        model_type=2,
        prefix="SP_V2_L2",
        init_macro="NR_W_SP_V2_L2_INIT",
        expected_num_floats=29060 + 8,
    ),
    ModelExportSpec(
        name="mlp_mixer_l1_s48",
        ckpt_path=REPO_ROOT / "results/run_11_3gpp_3p5g_144re/mlp_mixer_l1_s48/best.pt",
        meta_path=None,
        out_stem="mlp_mixer_l1_s48_weights",
        model_type=3,
        prefix="MLP_MIXER_L1",
        init_macro="NR_W_MLP_MIXER_L1_INIT",
        expected_num_floats=49096,
    ),
)


def _to_f32_flat(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.detach().cpu().to(torch.float32).contiguous().numpy().reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite value detected in exported tensor.")
    return arr.astype("<f4", copy=False)


def _fmt_c_float(val: float) -> str:
    v32 = float(np.float32(val))
    if not math.isfinite(v32):
        raise ValueError(f"Non-finite float value: {val}")
    s = f"{v32:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    lit = s + "f"
    # Guarantee bit-exact float32 round-trip
    if np.float32(float(s)) != np.float32(v32):
        s_repr = repr(v32)
        if "." not in s_repr and "e" not in s_repr and "E" not in s_repr:
            s_repr += ".0"
        lit = s_repr + "f"
    return lit


def _format_c_array(symbol: str, arr: np.ndarray, per_line: int = 8) -> str:
    flat = arr.reshape(-1)
    lines: List[str] = [f"static const float {symbol}[{flat.size}] NR_SSB_ALIGN32 = {{"]
    for i in range(0, flat.size, per_line):
        chunk = flat[i : i + per_line]
        formatted = ", ".join(_fmt_c_float(float(x)) for x in chunk)
        trailing = "," if (i + per_line) < flat.size else ""
        lines.append(f"    {formatted}{trailing}")
    lines.append("};")
    return "\n".join(lines)


def _extract_sp_sepmixer_v2(
    spec: ModelExportSpec,
) -> Tuple[Tuple[int, ...], List[Tuple[str, np.ndarray]], Dict[str, object]]:
    ckpt = torch.load(spec.ckpt_path, map_location="cpu", weights_only=False)
    sd: Dict[str, torch.Tensor] = ckpt["model_state_dict"]
    kwargs: Dict[str, object] = dict(ckpt["model_kwargs"])

    num_layers = int(kwargs["num_layers"])
    d_model = int(kwargs["d_model"])
    in_channels = int(kwargs.get("in_channels", 5))
    global_rank = int(kwargs.get("global_token_rank", 16))
    se_reduction = int(kwargs.get("se_reduction", 4))
    d_se = d_model // se_reduction
    mlp_ratio = float(kwargs.get("mlp_ratio", 2.0))
    d_mlp = int(round(d_model * mlp_ratio))
    bridge_gap = 1 if kwargs.get("gap_mode", "bridge_gap") == "bridge_gap" else 0
    use_sp_film = 1 if kwargs.get("use_sp_film", True) else 0
    use_shrink_gate = 1 if kwargs.get("use_shrink_gate", True) else 0
    residual_skip = 1

    if spec.meta_path is not None and spec.meta_path.exists():
        meta = json.loads(spec.meta_path.read_text(encoding="utf-8"))
        mu_sp_list = meta["mu_sp"]
        std_sp_list = meta["std_sp"]
    else:
        mu_sp_list = ckpt["mu_sp"]
        std_sp_list = ckpt["std_sp"]

    mu_sp = np.array(mu_sp_list, dtype="<f4")
    inv_std_sp = np.array(
        [np.float32(1.0 / max(float(s), 1e-6)) for s in std_sp_list],
        dtype="<f4",
    )

    tensors: List[Tuple[str, np.ndarray]] = [
        ("mu_sp", mu_sp),
        ("inv_std_sp", inv_std_sp),
        ("input_proj_w", _to_f32_flat(sd["input_proj.weight"])),
        ("input_proj_b", _to_f32_flat(sd["input_proj.bias"])),
        ("pos_embed", _to_f32_flat(sd["pos_embed"].squeeze(0).contiguous())),
        ("sp_mlp_fc1_w", _to_f32_flat(sd["sp_mlp.0.weight"])),
        ("sp_mlp_fc1_b", _to_f32_flat(sd["sp_mlp.0.bias"])),
        ("sp_mlp_fc2_w", _to_f32_flat(sd["sp_mlp.2.weight"])),
        ("sp_mlp_fc2_b", _to_f32_flat(sd["sp_mlp.2.bias"])),
        ("shrink_gate_w", _to_f32_flat(sd["shrink_gate_head.weight"])),
        ("shrink_gate_b", _to_f32_flat(sd["shrink_gate_head.bias"])),
    ]

    for l_idx in range(num_layers):
        b = f"blocks.{l_idx}"
        dwconv_tf = sd[f"{b}.dwconv_tf.weight"].squeeze(1).permute(1, 2, 0).contiguous()
        dwconv_dil = sd[f"{b}.dwconv_dil.weight"].squeeze(1).squeeze(-1).permute(1, 0).contiguous()
        tensors.extend(
            [
                (f"b{l_idx}_norm1_w", _to_f32_flat(sd[f"{b}.norm1.weight"])),
                (f"b{l_idx}_norm1_b", _to_f32_flat(sd[f"{b}.norm1.bias"])),
                (f"b{l_idx}_dwconv_tf_w", _to_f32_flat(dwconv_tf)),
                (f"b{l_idx}_dwconv_tf_b", _to_f32_flat(sd[f"{b}.dwconv_tf.bias"])),
                (f"b{l_idx}_dwconv_dil_w", _to_f32_flat(dwconv_dil)),
                (f"b{l_idx}_dwconv_dil_b", _to_f32_flat(sd[f"{b}.dwconv_dil.bias"])),
                (f"b{l_idx}_global_fc1_w", _to_f32_flat(sd[f"{b}.global_token_mlp.0.weight"])),
                (f"b{l_idx}_global_fc1_b", _to_f32_flat(sd[f"{b}.global_token_mlp.0.bias"])),
                (f"b{l_idx}_global_fc2_w", _to_f32_flat(sd[f"{b}.global_token_mlp.2.weight"])),
                (f"b{l_idx}_global_fc2_b", _to_f32_flat(sd[f"{b}.global_token_mlp.2.bias"])),
                (f"b{l_idx}_norm2_w", _to_f32_flat(sd[f"{b}.norm2.weight"])),
                (f"b{l_idx}_norm2_b", _to_f32_flat(sd[f"{b}.norm2.bias"])),
                (f"b{l_idx}_se_fc1_w", _to_f32_flat(sd[f"{b}.se.0.weight"])),
                (f"b{l_idx}_se_fc1_b", _to_f32_flat(sd[f"{b}.se.0.bias"])),
                (f"b{l_idx}_se_fc2_w", _to_f32_flat(sd[f"{b}.se.2.weight"])),
                (f"b{l_idx}_se_fc2_b", _to_f32_flat(sd[f"{b}.se.2.bias"])),
                (f"b{l_idx}_channel_fc1_w", _to_f32_flat(sd[f"{b}.channel_mlp.0.weight"])),
                (f"b{l_idx}_channel_fc1_b", _to_f32_flat(sd[f"{b}.channel_mlp.0.bias"])),
                (f"b{l_idx}_channel_fc2_w", _to_f32_flat(sd[f"{b}.channel_mlp.2.weight"])),
                (f"b{l_idx}_channel_fc2_b", _to_f32_flat(sd[f"{b}.channel_mlp.2.bias"])),
            ]
        )

    tensors.extend(
        [
            ("pre_head_norm_w", _to_f32_flat(sd["pre_head_norm.weight"])),
            ("pre_head_norm_b", _to_f32_flat(sd["pre_head_norm.bias"])),
            ("output_proj_w", _to_f32_flat(sd["output_proj.weight"])),
            ("output_proj_b", _to_f32_flat(sd["output_proj.bias"])),
        ]
    )

    flags = (
        (bridge_gap << 0)
        | (use_sp_film << 1)
        | (use_shrink_gate << 2)
        | (residual_skip << 3)
    )
    header_meta = (
        spec.model_type,
        num_layers,
        d_model,
        in_channels,
        global_rank,
        se_reduction,
        d_mlp,
        flags,
    )
    info = {
        "num_layers": num_layers,
        "d_model": d_model,
        "d_se": d_se,
        "d_mlp": d_mlp,
        "global_token_rank": global_rank,
        "bridge_gap": bridge_gap,
        "use_sp_film": use_sp_film,
        "use_shrink_gate": use_shrink_gate,
        "residual_skip": residual_skip,
    }
    return header_meta, tensors, info


def _extract_mlp_mixer(
    spec: ModelExportSpec,
) -> Tuple[Tuple[int, ...], List[Tuple[str, np.ndarray]], Dict[str, object]]:
    ckpt = torch.load(spec.ckpt_path, map_location="cpu", weights_only=False)
    sd: Dict[str, torch.Tensor] = ckpt["model_state_dict"]
    kwargs: Dict[str, object] = dict(ckpt["model_kwargs"])

    num_layers = int(kwargs["num_layers"])
    d_model = int(kwargs["d_model"])
    in_channels = int(kwargs.get("in_channels", 2))
    token_mlp_dim = int(kwargs["token_mlp_dim"])
    channel_mlp_dim = int(kwargs["channel_mlp_dim"])

    tensors: List[Tuple[str, np.ndarray]] = [
        ("input_proj_w", _to_f32_flat(sd["input_proj.weight"])),
        ("input_proj_b", _to_f32_flat(sd["input_proj.bias"])),
    ]

    for l_idx in range(num_layers):
        b = f"mixer_blocks.{l_idx}"
        tensors.extend(
            [
                (f"b{l_idx}_norm1_w", _to_f32_flat(sd[f"{b}.norm1.weight"])),
                (f"b{l_idx}_norm1_b", _to_f32_flat(sd[f"{b}.norm1.bias"])),
                (f"b{l_idx}_token_fc1_w", _to_f32_flat(sd[f"{b}.token_mlp.0.weight"])),
                (f"b{l_idx}_token_fc1_b", _to_f32_flat(sd[f"{b}.token_mlp.0.bias"])),
                (f"b{l_idx}_token_fc2_w", _to_f32_flat(sd[f"{b}.token_mlp.3.weight"])),
                (f"b{l_idx}_token_fc2_b", _to_f32_flat(sd[f"{b}.token_mlp.3.bias"])),
                (f"b{l_idx}_norm2_w", _to_f32_flat(sd[f"{b}.norm2.weight"])),
                (f"b{l_idx}_norm2_b", _to_f32_flat(sd[f"{b}.norm2.bias"])),
                (f"b{l_idx}_channel_fc1_w", _to_f32_flat(sd[f"{b}.channel_mlp.0.weight"])),
                (f"b{l_idx}_channel_fc1_b", _to_f32_flat(sd[f"{b}.channel_mlp.0.bias"])),
                (f"b{l_idx}_channel_fc2_w", _to_f32_flat(sd[f"{b}.channel_mlp.3.weight"])),
                (f"b{l_idx}_channel_fc2_b", _to_f32_flat(sd[f"{b}.channel_mlp.3.bias"])),
            ]
        )

    tensors.extend(
        [
            ("pre_head_norm_w", _to_f32_flat(sd["pre_head_norm.weight"])),
            ("pre_head_norm_b", _to_f32_flat(sd["pre_head_norm.bias"])),
            ("output_proj_w", _to_f32_flat(sd["output_proj.weight"])),
            ("output_proj_b", _to_f32_flat(sd["output_proj.bias"])),
        ]
    )

    header_meta = (
        spec.model_type,
        num_layers,
        d_model,
        in_channels,
        token_mlp_dim,
        channel_mlp_dim,
        0,
        0,
    )
    info = {
        "num_layers": num_layers,
        "d_model": d_model,
        "token_mlp_dim": token_mlp_dim,
        "channel_mlp_dim": channel_mlp_dim,
    }
    return header_meta, tensors, info


def _build_sp_sepmixer_init_macro(spec: ModelExportSpec, info: Dict[str, object]) -> str:
    p = f"NR_W_{spec.prefix}"
    num_layers = int(info["num_layers"])

    def _blk(l_idx: int) -> str:
        bp = f"{p}_B{l_idx}"
        fields = [
            f"{bp}_NORM1_W",
            f"{bp}_NORM1_B",
            f"{bp}_DWCONV_TF_W",
            f"{bp}_DWCONV_TF_B",
            f"{bp}_DWCONV_DIL_W",
            f"{bp}_DWCONV_DIL_B",
            f"{bp}_GLOBAL_FC1_W",
            f"{bp}_GLOBAL_FC1_B",
            f"{bp}_GLOBAL_FC2_W",
            f"{bp}_GLOBAL_FC2_B",
            f"{bp}_NORM2_W",
            f"{bp}_NORM2_B",
            f"{bp}_SE_FC1_W",
            f"{bp}_SE_FC1_B",
            f"{bp}_SE_FC2_W",
            f"{bp}_SE_FC2_B",
            f"{bp}_CHANNEL_FC1_W",
            f"{bp}_CHANNEL_FC1_B",
            f"{bp}_CHANNEL_FC2_W",
            f"{bp}_CHANNEL_FC2_B",
        ]
        return "{ " + ", ".join(fields) + " }"

    blk0 = _blk(0)
    blk1 = _blk(1) if num_layers > 1 else "{ " + ", ".join(["NULL"] * 20) + " }"

    lines = [
        f"#define {spec.init_macro} {{ \\",
        f"    {info['num_layers']}, \\",
        f"    {info['d_model']}, \\",
        f"    {info['d_se']}, \\",
        f"    {info['d_mlp']}, \\",
        f"    {info['global_token_rank']}, \\",
        f"    {info['bridge_gap']}, \\",
        f"    {info['use_sp_film']}, \\",
        f"    {info['use_shrink_gate']}, \\",
        f"    {info['residual_skip']}, \\",
        f"    {p}_MU_SP, \\",
        f"    {p}_INV_STD_SP, \\",
        f"    {p}_INPUT_PROJ_W, \\",
        f"    {p}_INPUT_PROJ_B, \\",
        f"    {p}_POS_EMBED, \\",
        f"    {p}_SP_MLP_FC1_W, \\",
        f"    {p}_SP_MLP_FC1_B, \\",
        f"    {p}_SP_MLP_FC2_W, \\",
        f"    {p}_SP_MLP_FC2_B, \\",
        f"    {p}_SHRINK_GATE_W, \\",
        f"    {p}_SHRINK_GATE_B, \\",
        f"    {{ \\",
        f"        {blk0}, \\",
        f"        {blk1} \\",
        f"    }}, \\",
        f"    {p}_PRE_HEAD_NORM_W, \\",
        f"    {p}_PRE_HEAD_NORM_B, \\",
        f"    {p}_OUTPUT_PROJ_W, \\",
        f"    {p}_OUTPUT_PROJ_B \\",
        "}",
    ]
    return "\n".join(lines)


def _build_mlp_mixer_init_macro(spec: ModelExportSpec, info: Dict[str, object]) -> str:
    p = f"NR_W_{spec.prefix}"
    num_layers = int(info["num_layers"])

    def _blk(l_idx: int) -> str:
        bp = f"{p}_B{l_idx}"
        fields = [
            f"{bp}_NORM1_W",
            f"{bp}_NORM1_B",
            f"{bp}_TOKEN_FC1_W",
            f"{bp}_TOKEN_FC1_B",
            f"{bp}_TOKEN_FC2_W",
            f"{bp}_TOKEN_FC2_B",
            f"{bp}_NORM2_W",
            f"{bp}_NORM2_B",
            f"{bp}_CHANNEL_FC1_W",
            f"{bp}_CHANNEL_FC1_B",
            f"{bp}_CHANNEL_FC2_W",
            f"{bp}_CHANNEL_FC2_B",
        ]
        return "{ " + ", ".join(fields) + " }"

    blk0 = _blk(0)
    blk1 = _blk(1) if num_layers > 1 else "{ " + ", ".join(["NULL"] * 12) + " }"

    lines = [
        f"#define {spec.init_macro} {{ \\",
        f"    {info['num_layers']}, \\",
        f"    {info['d_model']}, \\",
        f"    {info['token_mlp_dim']}, \\",
        f"    {info['channel_mlp_dim']}, \\",
        f"    {p}_INPUT_PROJ_W, \\",
        f"    {p}_INPUT_PROJ_B, \\",
        f"    {{ \\",
        f"        {blk0}, \\",
        f"        {blk1} \\",
        f"    }}, \\",
        f"    {p}_PRE_HEAD_NORM_W, \\",
        f"    {p}_PRE_HEAD_NORM_B, \\",
        f"    {p}_OUTPUT_PROJ_W, \\",
        f"    {p}_OUTPUT_PROJ_B \\",
        "}",
    ]
    return "\n".join(lines)


def _render_c_header(
    spec: ModelExportSpec,
    tensors: Sequence[Tuple[str, np.ndarray]],
    info: Dict[str, object],
) -> str:
    guard = f"NR_SSB_CE_{spec.prefix}_WEIGHTS_H"
    parts: List[str] = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "/* Auto-generated by scripts/export_oai_c_weights.py. Do not edit manually. */",
        '#include "nr_ssb_ce_weights.h"',
        "",
    ]

    for t_name, arr in tensors:
        sym = f"NR_W_{spec.prefix}_{t_name.upper()}"
        parts.append(_format_c_array(sym, arr))
        parts.append("")

    if spec.model_type in (1, 2):
        parts.append(_build_sp_sepmixer_init_macro(spec, info))
    else:
        parts.append(_build_mlp_mixer_init_macro(spec, info))

    parts.extend(["", f"#endif /* {guard} */", ""])
    return "\n".join(parts)


def export_one(spec: ModelExportSpec, out_dir: Path) -> Tuple[Path, Path, int, int, np.ndarray]:
    if spec.model_type in (1, 2):
        header_meta, tensors, info = _extract_sp_sepmixer_v2(spec)
    elif spec.model_type == 3:
        header_meta, tensors, info = _extract_mlp_mixer(spec)
    else:
        raise ValueError(f"Unsupported model_type: {spec.model_type}")

    payload = np.concatenate([arr for _, arr in tensors]).astype("<f4", copy=False)
    num_floats = int(payload.size)
    if num_floats != spec.expected_num_floats:
        raise ValueError(
            f"{spec.name}: expected {spec.expected_num_floats} floats, got {num_floats}"
        )

    payload_bytes = payload.tobytes(order="C")
    crc32 = zlib.crc32(payload_bytes) & 0xFFFFFFFF

    bin_header = struct.pack(
        "<12I",
        NR_SSB_CE_BIN_MAGIC,
        NR_SSB_CE_BIN_VERSION,
        *header_meta,
        num_floats,
        crc32,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{spec.out_stem}.bin"
    h_path = out_dir / f"{spec.out_stem}.h"

    bin_path.write_bytes(bin_header + payload_bytes)
    h_path.write_text(_render_c_header(spec, tensors, info), encoding="utf-8", newline="\n")

    return h_path, bin_path, num_floats, crc32, payload


_C_ARRAY_RE = re.compile(
    r"static\s+const\s+float\s+(NR_W_[A-Z0-9_]+)\[(\d+)\]\s+NR_SSB_ALIGN32\s*=\s*\{([^}]*)\};",
    re.MULTILINE | re.DOTALL,
)


def verify_one(spec: ModelExportSpec, out_dir: Path, expected_payload: np.ndarray) -> Tuple[int, int]:
    bin_path = out_dir / f"{spec.out_stem}.bin"
    h_path = out_dir / f"{spec.out_stem}.h"

    raw = bin_path.read_bytes()
    if len(raw) < 48:
        raise AssertionError(f"{bin_path}: file too small ({len(raw)} bytes)")

    fields = struct.unpack("<12I", raw[:48])
    magic, version, model_type, _, _, _, _, _, _, _, num_floats, file_crc = fields
    if magic != NR_SSB_CE_BIN_MAGIC:
        raise AssertionError(f"{bin_path}: bad magic 0x{magic:08X}")
    if version != NR_SSB_CE_BIN_VERSION:
        raise AssertionError(f"{bin_path}: bad version {version}")
    if model_type != spec.model_type:
        raise AssertionError(f"{bin_path}: model_type {model_type} != {spec.model_type}")
    if num_floats != spec.expected_num_floats:
        raise AssertionError(f"{bin_path}: num_floats {num_floats} != {spec.expected_num_floats}")

    payload_bytes = raw[48:]
    if len(payload_bytes) != num_floats * 4:
        raise AssertionError(
            f"{bin_path}: payload size {len(payload_bytes)} != {num_floats * 4}"
        )

    calc_crc = zlib.crc32(payload_bytes) & 0xFFFFFFFF
    if calc_crc != file_crc:
        raise AssertionError(
            f"{bin_path}: CRC32 mismatch 0x{calc_crc:08X} != 0x{file_crc:08X}"
        )

    bin_arr = np.frombuffer(payload_bytes, dtype="<f4")
    if not np.array_equal(bin_arr.view(np.uint32), expected_payload.view(np.uint32)):
        raise AssertionError(f"{bin_path}: bit-exact float32 mismatch against PyTorch checkpoint")

    # Verify C99 header arrays round-trip bit-exactly
    h_text = h_path.read_text(encoding="utf-8")
    matches = _C_ARRAY_RE.findall(h_text)
    if not matches:
        raise AssertionError(f"{h_path}: no C weight arrays found")

    h_chunks: List[np.ndarray] = []
    for sym, declared_len_str, body in matches:
        declared_len = int(declared_len_str)
        tokens = [tok.strip() for tok in body.split(",") if tok.strip()]
        if len(tokens) != declared_len:
            raise AssertionError(
                f"{h_path}: {sym} length {len(tokens)} != declared {declared_len}"
            )
        for tok in tokens:
            if not tok.endswith("f"):
                raise AssertionError(f"{h_path}: {sym} literal missing 'f' suffix: {tok}")
            num_part = tok[:-1]
            if "." not in num_part and "e" not in num_part and "E" not in num_part:
                raise AssertionError(f"{h_path}: {sym} invalid C float literal: {tok}")
        vals = np.array([np.float32(float(tok[:-1])) for tok in tokens], dtype="<f4")
        h_chunks.append(vals)

    h_arr = np.concatenate(h_chunks)
    if h_arr.size != expected_payload.size:
        raise AssertionError(
            f"{h_path}: total floats {h_arr.size} != {expected_payload.size}"
        )
    if not np.array_equal(h_arr.view(np.uint32), expected_payload.view(np.uint32)):
        raise AssertionError(f"{h_path}: bit-exact float32 mismatch in C99 header")

    if f"#define {spec.init_macro}" not in h_text:
        raise AssertionError(f"{h_path}: missing {spec.init_macro}")

    return num_floats, calc_crc


def main() -> int:
    parser = argparse.ArgumentParser(description="Export PyTorch SSB CE weights to OAI C99/.bin.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "deploy/oai_c/weights",
        help="Output directory for .h and .bin files.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify exported .bin CRC32 and bit-exact float32 round-trip for .bin and .h.",
    )
    args = parser.parse_args()

    for spec in SPECS:
        h_path, bin_path, num_floats, crc32, expected_payload = export_one(spec, args.out_dir)
        print(
            f"[EXPORT] {spec.name}: num_floats={num_floats}, "
            f"crc32=0x{crc32:08X}, h={h_path.name}, bin={bin_path.name}"
        )
        if args.verify:
            v_floats, v_crc = verify_one(spec, args.out_dir, expected_payload)
            print(
                f"[VERIFY] {spec.name}: PASS (num_floats={v_floats}, "
                f"crc32=0x{v_crc:08X}, bin+h bit-exact)"
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
