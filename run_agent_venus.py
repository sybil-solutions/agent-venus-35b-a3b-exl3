#!/usr/bin/env python3
"""
run_agent_venus.py - 100%-Resident inclusionAI/Agent-Venus-35BA3B (EXL3 3.0bpw, 5b dense / 6b lm_head / 3b MoE)
+ Built-in Fine-Tuned Multi-Token Prediction (mtp.layers.0, 4-bit MoE, 1-repo standalone!)
+ Optional Zero-Shot Qwen4-35B-A3B DFlash-2 (BLK=8, confidence-adaptive dynamic verify_M in 2..8)
+ Host RAM/NVMe Engram + 262,144-token (256K) Q4 / 384K K3V2 Sparse QSA + M=256 Chunked Prefill
on a single 16GB Blackwell GPU (RTX 5060 Ti 16GB).

Dual-backend (zero PyTorch):
  - --backend cuda : Native Linux / WSL2 NVIDIA CUDA Driver API (libcuda.so.1)
  - --backend usb  : Apple Silicon macOS + RTX 5060 Ti 16GB over Chestnut ASM2464 USB4 (tinygrad USB+NV)
  - --backend auto : Auto-selects native CUDA on Linux/Windows, USB+NV on macOS.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import math
import os
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import tokenizers

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import gpu_backend

MODEL_DIR = Path.home() / "models/agent-venus-35b-a3b-exl3-3.0bpw"
DFLASH_DIR = Path.home() / "models/qwen4-35b-a3b-dflash2"
QW4_MAX_GRPS = 448


def align256(n: int) -> int:
  return (n + 255) & ~255


def blk4_bytes(bits: int) -> int:
  return 4 * 8 * bits * 4 + 4 * 8 * 2  # 576B (4b), 448B (3b), 320B (2b)


def exl3_smem_bytes(tn: int, bits: int, half_k: bool = False) -> int:
  stages = 3 if (tn == 128 or bits <= 4) else 2
  tile_u16 = 16 * bits + (8 if half_k else 0)
  sh_a = 2 * 16 * 128 * 2
  sh_b = stages * 4 * (tn // 16) * (tile_u16 // 8) * 16
  epi = 16 * tn * 4
  return max(sh_a + sh_b, epi)


def _resolve_host_lib() -> Path:
  ext = "dylib" if sys.platform == "darwin" else "so"
  lib_path = ROOT / "host" / f"libagent_venus_host.{ext}"
  if not lib_path.exists():
    setup_sh = ROOT / "scripts" / "setup.sh"
    if setup_sh.exists():
      print(f"[Agent-Venus-35BA3B] Compiling host library {lib_path.name}...", flush=True)
      subprocess.run(["bash", str(setup_sh)], check=True)
  assert lib_path.exists(), f"Missing host library {lib_path}; run ./scripts/setup.sh"
  return lib_path


class SafetensorStore:
  def __init__(self, model_dir: Path, single_file: Path | None = None):
    self.files, self.headers, self.data_off = {}, {}, {}
    F_NOCACHE = 48
    if single_file is not None:
      f = open(single_file, "rb", buffering=0)
      if sys.platform == "darwin":
        try: fcntl.fcntl(f.fileno(), F_NOCACHE, 1)
        except Exception: pass
      n = struct.unpack("<Q", f.read(8))[0]
      hdr = json.loads(f.read(n))
      self.files[single_file.name] = f
      self.headers[single_file.name] = hdr
      self.data_off[single_file.name] = 8 + n
      self.weight_map = {k: single_file.name for k in hdr if k != "__metadata__"}
    else:
      idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
      self.weight_map = idx["weight_map"]
      for fn in sorted(set(self.weight_map.values())):
        p = model_dir / fn
        if not p.exists():
          continue
        f = open(p, "rb", buffering=0)
        if sys.platform == "darwin":
          try: fcntl.fcntl(f.fileno(), F_NOCACHE, 1)
          except Exception: pass
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        self.files[fn], self.headers[fn], self.data_off[fn] = f, hdr, 8 + n

  def has(self, key: str) -> bool:
    return key in self.weight_map and self.weight_map[key] in self.files

  def info(self, key: str):
    fn = self.weight_map[key]
    return fn, self.headers[fn][key]

  def read_bytes(self, key: str):
    fn, meta = self.info(key)
    f = self.files[fn]
    s, e = meta["data_offsets"]
    return os.pread(f.fileno(), e - s, self.data_off[fn] + s), meta["dtype"], meta["shape"]

  def close(self):
    for f in self.files.values():
      try: f.close()
      except Exception: pass
    self.files.clear()


class HostBridge:
  def __init__(self, model_dir: Path, dflash_dir: Path | None, ngram_cache_mb: int = 2048):
    lib = ctypes.CDLL(str(_resolve_host_lib()))
    lib.qw4h_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.qw4h_create.restype  = ctypes.c_void_p
    lib.qw4h_destroy.argtypes = [ctypes.c_void_p]
    lib.qw4h_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.qw4h_set_hist.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
    lib.qw4h_get_hist.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    lib.qw4h_decode_embed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p]
    lib.qw4h_lookup_ple.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.qw4h_prepare_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.qw4h_commit_slot.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
    lib.qw4h_df2_select_walk.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.qw4h_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double)]
    lib.qw4h_quantize_w8_rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qw4h_pread_gather.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    self.lib = lib
    df_p = str(dflash_dir).encode() if (dflash_dir is not None and dflash_dir.exists()) else b""
    self.h = lib.qw4h_create(str(model_dir).encode(), df_p, int(ngram_cache_mb))
    assert self.h, "qw4h_create failed!"

  def reset_slot(self, slot: int = 0):
    self.lib.qw4h_reset_slot(self.h, slot)

  def get_hist(self, slot: int = 0) -> tuple[int, int]:
    h0, h1 = ctypes.c_int64(), ctypes.c_int64()
    self.lib.qw4h_get_hist(self.h, slot, ctypes.byref(h0), ctypes.byref(h1))
    return int(h0.value), int(h1.value)

  def set_hist(self, slot: int, h0: int, h1: int):
    self.lib.qw4h_set_hist(self.h, slot, h0, h1)

  def decode_embed(self, toks: np.ndarray, out_f16: np.ndarray):
    self.lib.qw4h_decode_embed(self.h, toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(toks), out_f16.ctypes.data)

  def prepare_step(self, slot: int, toks: np.ndarray, commit_len: int, out_emb: np.ndarray, out_ple: np.ndarray):
    self.lib.qw4h_prepare_step(self.h, slot, toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                               len(toks), commit_len, out_emb.ctypes.data, out_ple.ctypes.data)

  def commit_slot(self, slot: int, toks: np.ndarray, commit_len: int):
    self.lib.qw4h_commit_slot(self.h, slot, toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), commit_len)

  def df2_select(self, top_v: np.ndarray, top_i: np.ndarray, gate_f16: np.ndarray, anchor: int, k: int, out_d: np.ndarray):
    self.lib.qw4h_df2_select_walk(self.h, top_v.ctypes.data, top_i.ctypes.data, gate_f16.ctypes.data, anchor, k, out_d.ctypes.data)

  def quantize_w8(self, raw_bytes: bytes, rows: int, cols: int, is_bf16: bool) -> tuple[bytes, bytes]:
    src = np.frombuffer(raw_bytes, dtype=np.uint16)
    w_i8 = np.empty((rows, cols), dtype=np.int8)
    w_sc = np.empty((rows,), dtype=np.uint16)
    self.lib.qw4h_quantize_w8_rows(src.ctypes.data, w_i8.ctypes.data, w_sc.ctypes.data, rows, cols, 1 if is_bf16 else 0)
    return w_i8.tobytes(), w_sc.tobytes()

  def pread_gather(self, fds: np.ndarray, dst_buf: np.ndarray, file_offs: np.ndarray, lens: np.ndarray, dst_offs: np.ndarray):
    self.lib.qw4h_pread_gather(fds.ctypes.data, dst_buf.ctypes.data, file_offs.ctypes.data,
                               lens.ctypes.data, dst_offs.ctypes.data, len(fds))

  def stats(self):
    rh, nm, ms = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_double()
    self.lib.qw4h_get_stats(self.h, ctypes.byref(rh), ctypes.byref(nm), ctypes.byref(ms))
    return int(rh.value), int(nm.value), float(ms.value)

  def close(self):
    if getattr(self, "h", None):
      self.lib.qw4h_destroy(self.h)
      self.h = None


def f16_bytes_to_bf16_bytes(raw: bytes) -> bytes:
  f32 = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
  return (f32.view(np.uint32) >> 16).astype(np.uint16).tobytes()


def bf16_bytes_to_f16_bytes(raw: bytes) -> bytes:
  u16 = np.frombuffer(raw, dtype=np.uint16)
  f32 = (u16.astype(np.uint32) << 16).view(np.float32)
  return f32.astype(np.float16).tobytes()


class AgentVenusRunner:
  H = 2048
  FF = 512
  HC_M = 4
  HC_DIM = 8192
  HC_R = 256
  NL = 40
  NE = 256
  TOPK = 8
  GDN_VH = 32
  GDN_QKV = 8192
  GDN_V = 4096
  QSA_QH = 16
  QSA_KVH = 2
  QSA_HD = 256
  QSA_QG = 8192
  QSA_KV = 512
  IDX_QH = 4
  IDX_HD = 128
  IDX_QK = 640
  VOCAB = 248320
  STOP_IDS = {248044, 248046}  # <|endoftext|>, <|im_end|>

  DF2_NL = 5
  DF2_I = 6144
  DF2_QH = 16
  DF2_KVH = 2
  DF2_HD = 128
  DF2_SWA = 2048
  DF2_BLK = 8
  DF2_MASK_ID = 248077
  DF2_TAPS = {20: 0, 24: 1, 28: 2, 32: 3, 36: 4}
  DF2_SEL_RANK = 256
  DF2_SEL_K = 16

  def __init__(self, model_dir: Path = MODEL_DIR, dflash_dir: Path | None = DFLASH_DIR,
               spec_mode: str = "mtp", mtp_k: int = 3, dyn_tau: float = 0.0,
               kv_mode: str = "q4", max_ctx: int = 262144, ngram_cache_mb: int = 2048,
               prefill_chunk: int = 256, backend: str = "auto", device_id: int = 0):
    t0 = time.perf_counter()
    assert kv_mode in ("q4", "k3v2"), f"Unsupported kv_mode={kv_mode}"
    assert spec_mode in ("mtp", "dflash2", "none"), f"Unsupported spec_mode={spec_mode}"
    self.model_dir = Path(model_dir)
    self.dflash_dir = Path(dflash_dir) if dflash_dir is not None else None
    self.spec_mode = spec_mode
    self.mtp_k = max(1, min(7, int(mtp_k)))
    self.dyn_tau = float(dyn_tau)
    self.kv_mode = kv_mode
    self.max_ctx = ((max_ctx + 31) // 32) * 32
    self.max_blocks = self.max_ctx // 4
    self.prefill_chunk = prefill_chunk
    self.n_sinks = 4
    self.n_recent = 128
    self.comp_a = 0.40 if kv_mode == "q4" else 0.55

    self.tok = tokenizers.Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
    if hasattr(self.tok, "compile"):
      self.tok = self.tok.compile()
    self.st = SafetensorStore(self.model_dir)

    want_df2 = (spec_mode == "dflash2") and (self.dflash_dir is not None) and (self.dflash_dir / "model.safetensors").exists()
    want_mtp = (spec_mode == "mtp") and self.st.has("mtp.fc_hidden.trellis")
    if spec_mode == "mtp" and not want_mtp:
      print("[Agent-Venus-35BA3B] WARN: mtp.* not found in checkpoint; falling back to none", flush=True)
      self.spec_mode = "none"
    elif spec_mode == "dflash2" and not want_df2:
      print("[Agent-Venus-35BA3B] WARN: DFlash-2 draft weights not found; falling back to none", flush=True)
      self.spec_mode = "none"
    self.has_df2 = want_df2
    self.has_mtp = want_mtp

    self.host = HostBridge(self.model_dir, self.dflash_dir if self.has_df2 else None, ngram_cache_mb=ngram_cache_mb)
    self.st_df2 = SafetensorStore(self.dflash_dir, single_file=self.dflash_dir / "model.safetensors") if self.has_df2 else None

    self.ctx, ModuleCls, self.cc, self.backend_name = gpu_backend.create_backend(backend=backend, device_id=device_id)
    cubin_dir = gpu_backend.resolve_cubin_dir(self.cc)
    self.mod_ops  = ModuleCls(self.ctx, (cubin_dir / "agent_venus_ops_sm120.cubin").read_bytes())
    self.mod_moe  = ModuleCls(self.ctx, (cubin_dir / "agent_venus_moe_grouped_sm120.cubin").read_bytes())
    self.mod_exl3 = ModuleCls(self.ctx, (cubin_dir / "exl3_splitk_sm120.cubin").read_bytes())
    self.mod_gemv = ModuleCls(self.ctx, (cubin_dir / "exl3_gemv_fp32_sm120.cubin").read_bytes())

    op = self.mod_ops.kernels
    self.k_init_streams = op["qw4_init_streams_f16"]
    self.k_gr_norm      = op["qw4_gr_apply_rmsnorm_i8"]
    self.k_q_f32_i8     = op["qw4_quant_f32_to_i8"]
    self.k_q_f16_i8     = op["qw4_quant_f16_to_i8"]
    self.k_w8a8         = op["qw4_w8a8_gemm_tc_sm120"]
    self.k_w8a8_n16     = op["qw4_w8a8_gemm_n16_sm120"]
    self.k_w8a8_m32n32  = op["qw4_w8a8_gemm_m32n32_sm120"]
    self.k_gr_up_mix    = op["qw4_gr_up_mix_w8_tc_sm120"]
    self.k_f16_gemm     = op["qw4_f16_gemm_act"]
    self.k_rt_shg       = op["qw4_router_and_shgate_f16"]
    self.k_gdn_ab       = op["qw4_gdn_ab_f16"]
    self.k_ple_gn       = op["qw4_ple_gate_norm"]
    self.k_ple_conv     = op["qw4_ple_dilated_conv_add"]
    self.k_ple_commit   = op["qw4_ple_conv_commit_ind"]
    self.k_gdn_conv     = op["qw4_gdn_conv_silu"]
    self.k_gdn_ccommit  = op["qw4_gdn_conv_commit_ind"]
    self.k_gdn_delta    = op["qw4_gdn_delta_bf16"]
    self.k_gdn_dcommit  = op["qw4_gdn_delta_commit_bf16_ind"]
    self.k_gdn_norm     = op["qw4_gdn_rmsnorm_gate"]
    self.k_qsa_store_q4   = op["qw4_qsa_store_q4_ind"]
    self.k_qsa_attn_q4    = op["qw4_qsa_attn_q4_split_ind"]
    self.k_qsa_store_k3v2 = op["qw4_qsa_store_k3v2_ind"]
    self.k_qsa_attn_k3v2  = op["qw4_qsa_attn_k3v2_split_ind"]
    self.k_qsa_store    = self.k_qsa_store_q4 if kv_mode == "q4" else self.k_qsa_store_k3v2
    self.k_qsa_attn     = self.k_qsa_attn_q4  if kv_mode == "q4" else self.k_qsa_attn_k3v2
    self.k_qsa_red      = op["qw4_qsa_attn_reduce_gate"]
    self.k_idx_qk       = op["qw4_qsa_idx_qk_update_ind"]
    self.k_idx_pool     = op["qw4_qsa_idx_pool_blocks_ind"]
    self.k_idx_score    = op["qw4_qsa_idx_score_blocks_ind"]
    self.k_idx_sel      = op["qw4_qsa_idx_select_top512_ind"]
    self.k_router       = op["qw4_router_topk8_f32"]
    self.k_swiglu       = op["qw4_swiglu_f16"]
    self.k_moe_comb     = op["qw4_moe_combine_shared_f32"]
    self.k_argmax       = op["qw4_argmax_f32"]
    self.k_topk32       = op["qw4_topk32_f32"]
    self.k_zero_u32     = op["qw4_zero_u32"]
    # Built-in MTP ops
    self.k_mtp_save_h   = op["qw4_mtp_apply_res_save_h"]
    self.k_mtp_norms    = op["qw4_mtp_pre_fc_norms"]
    self.k_mtp_add_eh   = op["qw4_mtp_add_eh"]
    self.k_mtp_save_last = op["qw4_mtp_save_last_h"]
    # DFlash-2 ops
    self.k_df2_tap      = op["qw4_df2_capture_tap_f16"]
    self.k_df2_f16_f32  = op["qw4_df2_f16_to_f32"]
    self.k_df2_norm     = op["qw4_df2_rmsnorm_i8"]
    self.k_df2_cprep    = op["qw4_df2_dynconv_prep_i8"]
    self.k_df2_cfin     = op["qw4_df2_dynconv_fin_add_f32"]
    self.k_df2_qknr     = op["qw4_df2_qk_norm_rope_kv_ind"]
    self.k_df2_swa      = op["qw4_df2_swa_attn_causal_split_ind"]
    self.k_df2_swared   = op["qw4_df2_swa_reduce_i8"]
    self.k_df2_swiglu   = op["qw4_df2_swiglu_i8"]
    self.k_df2_topk16   = op["qw4_df2_topk16_f32"]
    self.k_df2_packbar1 = op["qw4_df2_pack_bar1"]

    # Resolve EXL3 MoE (3-bit & 4-bit) & Multi-M-tile / M64 Dense kernels (4/5/6/7-bit)
    self.k_moe_group = self.mod_moe.kernels["qwen4_moe_group_slots_256"]
    self.k_moe_m1 = {}       # (bits, fp32_out, tn) -> Kernel
    self.k_moe_grp = {}      # (bits, fp32_out, tn) -> Kernel
    self.k_dense_mtile = {}  # (bits, fp32_out, tn) -> Kernel
    self.k_dense_m64 = {}    # (bits, fp32_out) -> Kernel
    for nm, k in self.mod_moe.kernels.items():
      for b in (3, 4):
        for fp32_flag, tag in ((False, "Lb0"), (True, "Lb1")):
          for tn in (128, 256):
            if "exl3_moe_splitk_kernel" in nm and f"Li{b}ELb0E{tag}ELi2ELi{tn}E" in nm:
              self.k_moe_m1[(b, fp32_flag, tn)] = k
            if "qwen4_moe_grouped_splitk_kernel" in nm and f"Li{b}ELb0E{tag}ELi2ELi{tn}E" in nm:
              self.k_moe_grp[(b, fp32_flag, tn)] = k
      for b in (4, 5, 6, 7):
        for fp32_flag, tag in ((False, "Lb0"), (True, "Lb1")):
          for tn in (128, 256):
            if "qwen4_dense_mtile_splitk_kernel" in nm and f"Li{b}ELb0E{tag}ELi2ELi{tn}E" in nm:
              self.k_dense_mtile[(b, fp32_flag, tn)] = k
          if "qwen4_dense_m64_kernel" in nm and f"Li{b}ELb0E{tag}ELi2E" in nm:
            self.k_dense_m64[(b, fp32_flag)] = k
    for b in (3, 4):
      for fp32_flag in (False, True):
        for tn in (128, 256):
          assert (b, fp32_flag, tn) in self.k_moe_m1, f"Missing moe_m1 {(b, fp32_flag, tn)}"
          assert (b, fp32_flag, tn) in self.k_moe_grp, f"Missing moe_grp {(b, fp32_flag, tn)}"

    self._load_base_weights()
    self._load_mtp_weights()
    self._load_df2_weights()
    self.st.close()
    self._alloc_kv_and_state()
    self._alloc_scratch()

    M_buf = max(prefill_chunk, 256)
    self._h_ep = np.empty((2 * M_buf, self.H), dtype=np.float16)
    self._h_df2_emb = np.empty((self.DF2_BLK, self.H), dtype=np.float16)
    self._h_df2_toks = np.full(self.DF2_BLK, self.DF2_MASK_ID, dtype=np.int32)
    self._h_df2_tok1 = np.empty(1, dtype=np.int32)
    self._h_draft_out = np.empty(self.DF2_BLK - 1, dtype=np.int32)
    if self.has_df2:
      self.host.decode_embed(self._h_df2_toks, self._h_df2_emb)
      self.ctx.ace.h2d(self.s["df2_emb"], memoryview(self._h_df2_emb).cast("B"))
      self.ctx.synchronize()

    self.graphs = {}
    self.pos = 0
    self.df2_ctx_len = 0
    self.reset_state()

    tot_vram = self.base_w_bytes + self.mtp_w_bytes + self.df2_w_bytes + self.kv_state_bytes + self.scratch_bytes
    print(f"[Agent-Venus-35BA3B] Ready in {time.perf_counter()-t0:.1f}s | spec={self.spec_mode} | "
          f"dense={self.dense_bits}b lm_head={self.lm_head_bits}b | base_w={self.base_w_bytes/1073741824:.3f} GiB | "
          f"mtp={self.mtp_w_bytes/1048576:.1f} MiB | df2={self.df2_w_bytes/1048576:.1f} MiB | "
          f"kv+state({kv_mode},{self.max_ctx//1024}K)={self.kv_state_bytes/1073741824:.3f} GiB | "
          f"scratch={self.scratch_bytes/1048576:.1f} MiB | TOTAL={tot_vram/1073741824:.3f} GiB", flush=True)

  def _detect_bits(self, prefix: str) -> int:
    _, meta = self.st.info(prefix + ".trellis")
    u16_per_tile = int(meta["shape"][2])
    assert u16_per_tile % 16 == 0, f"Unexpected half_k trellis {prefix}: shape={meta['shape']}"
    return u16_per_tile // 16

  def _load_base_weights(self):
    t0 = time.perf_counter()
    total_b, lay_b = 0, {}
    def res_b(tag, nb):
      nonlocal total_b
      off = total_b; total_b += align256(nb); lay_b[tag] = (off, nb); return off

    def res_exl3(tag, prefix):
      for suf in (".trellis", ".suh", ".svh"):
        _, m = self.st.info(prefix + suf)
        res_b(tag + suf, m["data_offsets"][1] - m["data_offsets"][0])

    def res_hc(tag, has_inject):
      res_b(tag + ".norm", self.HC_DIM * 2)
      res_b(tag + ".down.i8", self.HC_R * self.HC_DIM)
      res_b(tag + ".down.sc", self.HC_R * 2)
      res_b(tag + ".up.i8", self.HC_DIM * self.HC_R)
      res_b(tag + ".up.sc", self.HC_DIM * 2)
      if has_inject:
        res_b(tag + ".inject", self.HC_M * self.HC_DIM * 2)

    res_b("ple.key.i8", self.HC_DIM * self.H); res_b("ple.key.sc", self.HC_DIM * 2)
    res_b("ple.val.i8", self.H * self.H);      res_b("ple.val.sc", self.H * 2)
    res_b("ple.norm_key", self.HC_DIM * 2)
    res_b("ple.norm_query", self.HC_DIM * 2)
    res_b("ple.norm_conv", self.HC_DIM * 2)
    res_b("ple.conv1d", self.HC_DIM * 4 * 2)

    self.layer_types = []
    for l in range(self.NL):
      lp = f"model.language_model.layers.{l}"
      is_qsa = self.st.has(f"{lp}.self_attn.q_proj.trellis")
      self.layer_types.append(is_qsa)
      res_hc(f"L{l}.ahc", True)
      res_hc(f"L{l}.mhc", True)
      if not is_qsa:
        res_exl3(f"L{l}.gdn.qkv", f"{lp}.linear_attn.in_proj_qkv")
        res_exl3(f"L{l}.gdn.z",   f"{lp}.linear_attn.in_proj_z")
        res_exl3(f"L{l}.gdn.out", f"{lp}.linear_attn.out_proj")
        res_b(f"L{l}.gdn.a", self.GDN_VH * self.H * 2)
        res_b(f"L{l}.gdn.b", self.GDN_VH * self.H * 2)
        res_b(f"L{l}.gdn.conv", self.GDN_QKV * 4 * 2)
        res_b(f"L{l}.gdn.dt", self.GDN_VH * 2)
        res_b(f"L{l}.gdn.alog", self.GDN_VH * 2)
        res_b(f"L{l}.gdn.norm", 128 * 2)
      else:
        res_exl3(f"L{l}.qsa.q",   f"{lp}.self_attn.q_proj")
        res_exl3(f"L{l}.qsa.k",   f"{lp}.self_attn.k_proj")
        res_exl3(f"L{l}.qsa.v",   f"{lp}.self_attn.v_proj")
        res_exl3(f"L{l}.qsa.o",   f"{lp}.self_attn.o_proj")
        res_exl3(f"L{l}.qsa.iqk", f"{lp}.self_attn.indexer.index_qk_proj")
        res_b(f"L{l}.qsa.qnorm", self.QSA_HD * 2)
        res_b(f"L{l}.qsa.knorm", self.QSA_HD * 2)
        res_b(f"L{l}.qsa.iqln",  self.IDX_HD * 2)
        res_b(f"L{l}.qsa.ikln",  self.IDX_HD * 2)
      res_b(f"L{l}.router", self.NE * self.H * 2)
      res_b(f"L{l}.sh_gate_w", self.H * 2)
      res_exl3(f"L{l}.sh.gate", f"{lp}.mlp.shared_expert.gate_proj")
      res_exl3(f"L{l}.sh.up",   f"{lp}.mlp.shared_expert.up_proj")
      res_exl3(f"L{l}.sh.down", f"{lp}.mlp.shared_expert.down_proj")

    res_hc("final_hc", False)
    res_exl3("lm_head", "lm_head")

    self.d_dense_w = self.ctx.malloc(total_b)
    STAGE_MAX = 32 * 1024 * 1024
    stage, stage_base = bytearray(), 0
    def flush_b():
      nonlocal stage, stage_base
      if stage:
        self.ctx.write_vram(self.d_dense_w + stage_base, bytes(stage))
        stage_base += len(stage); stage = bytearray()
    def emit_b(tag, raw: bytes):
      nonlocal stage, stage_base
      off, nb = lay_b[tag]
      assert len(raw) == nb and off == stage_base + len(stage), f"{tag}: got {len(raw)} vs {nb}"
      pad = align256(nb) - nb
      if len(stage) + nb + pad > STAGE_MAX and stage: flush_b()
      if nb + pad > STAGE_MAX:
        flush_b()
        for p in range(0, nb, STAGE_MAX): self.ctx.write_vram(self.d_dense_w + off + p, raw[p:p+STAGE_MAX])
        if pad: self.ctx.write_vram(self.d_dense_w + off + nb, bytes(pad))
        stage_base = off + nb + pad
      else:
        stage.extend(raw)
        if pad: stage.extend(bytes(pad))

    def emit_exl3(tag, prefix, K, N):
      bits = self._detect_bits(prefix)
      for suf in (".trellis", ".suh", ".svh"):
        raw, _, _ = self.st.read_bytes(prefix + suf)
        emit_b(tag + suf, raw)
      return (self.d_dense_w + lay_b[tag + ".trellis"][0],
              self.d_dense_w + lay_b[tag + ".suh"][0],
              self.d_dense_w + lay_b[tag + ".svh"][0], K, N, bits)

    def emit_hc(tag, prefix, has_inject):
      nw, nt, _ = self.st.read_bytes(f"{prefix}.hc_norm.weight")
      emit_b(tag + ".norm", bf16_bytes_to_f16_bytes(nw) if nt == "BF16" else nw)
      dw, dt, _ = self.st.read_bytes(f"{prefix}.input_mix_weight_down.weight")
      di8, dsc = self.host.quantize_w8(dw, self.HC_R, self.HC_DIM, dt == "BF16")
      emit_b(tag + ".down.i8", di8); emit_b(tag + ".down.sc", dsc)
      uw, ut, _ = self.st.read_bytes(f"{prefix}.input_mix_weight_up.weight")
      ui8, usc = self.host.quantize_w8(uw, self.HC_DIM, self.HC_R, ut == "BF16")
      emit_b(tag + ".up.i8", ui8); emit_b(tag + ".up.sc", usc)
      inj_va = 0
      if has_inject:
        iw, it, _ = self.st.read_bytes(f"{prefix}.block_inject_weight.weight")
        emit_b(tag + ".inject", bf16_bytes_to_f16_bytes(iw) if it == "BF16" else iw)
        inj_va = self.d_dense_w + lay_b[tag + ".inject"][0]
      return {
        "norm": self.d_dense_w + lay_b[tag + ".norm"][0],
        "down_i8": self.d_dense_w + lay_b[tag + ".down.i8"][0],
        "down_sc": self.d_dense_w + lay_b[tag + ".down.sc"][0],
        "up_i8": self.d_dense_w + lay_b[tag + ".up.i8"][0],
        "up_sc": self.d_dense_w + lay_b[tag + ".up.sc"][0],
        "inject": inj_va,
      }

    ple_p = "model.language_model.layers.1.ple"
    pk, pkt, _ = self.st.read_bytes(f"{ple_p}.key_proj.weight")
    pki8, pksc = self.host.quantize_w8(pk, self.HC_DIM, self.H, pkt == "BF16")
    emit_b("ple.key.i8", pki8); emit_b("ple.key.sc", pksc)
    pv, pvt, _ = self.st.read_bytes(f"{ple_p}.value_proj.weight")
    pvi8, pvsc = self.host.quantize_w8(pv, self.H, self.H, pvt == "BF16")
    emit_b("ple.val.i8", pvi8); emit_b("ple.val.sc", pvsc)
    for nm, k in [("ple.norm_key", "norm_key"), ("ple.norm_query", "norm_query"), ("ple.norm_conv", "norm_conv")]:
      rb, dt, _ = self.st.read_bytes(f"{ple_p}.{k}.weight")
      emit_b(nm, f16_bytes_to_bf16_bytes(rb) if dt == "F16" else rb)
    cw, cwt, _ = self.st.read_bytes(f"{ple_p}.conv1d.weight")
    emit_b("ple.conv1d", bf16_bytes_to_f16_bytes(cw) if cwt == "BF16" else cw)
    self.ple = {
      "key_i8": self.d_dense_w + lay_b["ple.key.i8"][0], "key_sc": self.d_dense_w + lay_b["ple.key.sc"][0],
      "val_i8": self.d_dense_w + lay_b["ple.val.i8"][0], "val_sc": self.d_dense_w + lay_b["ple.val.sc"][0],
      "norm_key": self.d_dense_w + lay_b["ple.norm_key"][0],
      "norm_query": self.d_dense_w + lay_b["ple.norm_query"][0],
      "norm_conv": self.d_dense_w + lay_b["ple.norm_conv"][0],
      "conv1d": self.d_dense_w + lay_b["ple.conv1d"][0],
    }

    self.layers = []
    qsa_idx, gdn_idx = 0, 0
    for l in range(self.NL):
      lp = f"model.language_model.layers.{l}"
      is_qsa = self.layer_types[l]
      ld = {
        "is_qsa": is_qsa,
        "ahc": emit_hc(f"L{l}.ahc", f"{lp}.attn_hyper_connection", True),
        "mhc": emit_hc(f"L{l}.mhc", f"{lp}.mlp_hyper_connection", True),
      }
      if not is_qsa:
        ld["gdn_idx"] = gdn_idx; gdn_idx += 1
        ld["gdn_qkv"] = emit_exl3(f"L{l}.gdn.qkv", f"{lp}.linear_attn.in_proj_qkv", self.H, self.GDN_QKV)
        ld["gdn_z"]   = emit_exl3(f"L{l}.gdn.z",   f"{lp}.linear_attn.in_proj_z",   self.H, self.GDN_V)
        ld["gdn_out"] = emit_exl3(f"L{l}.gdn.out", f"{lp}.linear_attn.out_proj",    self.GDN_V, self.H)
        for tag, suf in [("a", "in_proj_a.weight"), ("b", "in_proj_b.weight"), ("conv", "conv1d.weight"),
                         ("dt", "dt_bias"), ("alog", "A_log"), ("norm", "norm.weight")]:
          rb, dt, _ = self.st.read_bytes(f"{lp}.linear_attn.{suf}")
          if tag in ("a", "b") and dt == "BF16": rb = bf16_bytes_to_f16_bytes(rb)
          elif tag not in ("a", "b") and dt == "F16": rb = f16_bytes_to_bf16_bytes(rb)
          emit_b(f"L{l}.gdn.{tag}", rb)
          ld[f"gdn_{tag}"] = self.d_dense_w + lay_b[f"L{l}.gdn.{tag}"][0]
      else:
        ld["qsa_idx"] = qsa_idx; qsa_idx += 1
        ld["qsa_q"]   = emit_exl3(f"L{l}.qsa.q",   f"{lp}.self_attn.q_proj", self.H, self.QSA_QG)
        ld["qsa_k"]   = emit_exl3(f"L{l}.qsa.k",   f"{lp}.self_attn.k_proj", self.H, self.QSA_KV)
        ld["qsa_v"]   = emit_exl3(f"L{l}.qsa.v",   f"{lp}.self_attn.v_proj", self.H, self.QSA_KV)
        ld["qsa_o"]   = emit_exl3(f"L{l}.qsa.o",   f"{lp}.self_attn.o_proj", self.QSA_QH * self.QSA_HD, self.H)
        ld["qsa_iqk"] = emit_exl3(f"L{l}.qsa.iqk", f"{lp}.self_attn.indexer.index_qk_proj", self.H, self.IDX_QK)
        for tag, suf in [("qnorm", "q_norm.weight"), ("knorm", "k_norm.weight"),
                         ("iqln", "indexer.q_layernorm.weight"), ("ikln", "indexer.k_layernorm.weight")]:
          rb, dt, _ = self.st.read_bytes(f"{lp}.self_attn.{suf}")
          if dt == "F16": rb = f16_bytes_to_bf16_bytes(rb)
          emit_b(f"L{l}.qsa.{tag}", rb)
          ld[f"qsa_{tag}"] = self.d_dense_w + lay_b[f"L{l}.qsa.{tag}"][0]

      rt_b, rt_t, _ = self.st.read_bytes(f"{lp}.mlp.gate.weight")
      emit_b(f"L{l}.router", bf16_bytes_to_f16_bytes(rt_b) if rt_t == "BF16" else rt_b)
      ld["router"] = self.d_dense_w + lay_b[f"L{l}.router"][0]

      sg_b, sg_t, _ = self.st.read_bytes(f"{lp}.mlp.shared_expert_gate.weight")
      emit_b(f"L{l}.sh_gate_w", bf16_bytes_to_f16_bytes(sg_b) if sg_t == "BF16" else sg_b)
      ld["sh_gate_w"] = self.d_dense_w + lay_b[f"L{l}.sh_gate_w"][0]

      ld["sh_gate"] = emit_exl3(f"L{l}.sh.gate", f"{lp}.mlp.shared_expert.gate_proj", self.H, self.FF)
      ld["sh_up"]   = emit_exl3(f"L{l}.sh.up",   f"{lp}.mlp.shared_expert.up_proj",   self.H, self.FF)
      ld["sh_down"] = emit_exl3(f"L{l}.sh.down", f"{lp}.mlp.shared_expert.down_proj", self.FF, self.H)
      self.layers.append(ld)

    self.final_hc = emit_hc("final_hc", "model.language_model.hyper_connection_mixer", False)
    self.lm_head  = emit_exl3("lm_head", "lm_head", self.H, self.VOCAB)
    self.dense_bits = self.layers[0]["gdn_qkv"][5]
    self.lm_head_bits = self.lm_head[5]
    flush_b()

    # Slab A: 40 layers x 256 routed 3-bit experts (11.397 GiB)
    tr_b = 128 * 32 * 48 * 2
    stride_u16 = tr_b // 2
    per_proj_bytes = align256(self.NE * tr_b) + align256(self.NE * 2048 * 2) + align256(self.NE * 512 * 2)
    per_layer_moe = 3 * per_proj_bytes
    total_moe = self.NL * per_layer_moe
    self.d_moe_w = self.ctx.malloc(total_moe)
    self.base_w_bytes = total_b + total_moe
    print(f"[Agent-Venus-35BA3B] Loaded dense({self.dense_bits}b)+lm_head({self.lm_head_bits}b)+HC+PLE "
          f"({total_b/1073741824:.3f} GiB) in {time.perf_counter()-t0:.1f}s; streaming 10,240 3-bit experts ({total_moe/1073741824:.3f} GiB)...", flush=True)

    t1 = time.perf_counter()
    jobs = []
    for l in range(self.NL):
      lp = f"model.language_model.layers.{l}.mlp.experts"
      base_l = self.d_moe_w + l * per_layer_moe
      for pi, (pname, K, N) in enumerate([("gate_proj", self.H, self.FF), ("up_proj", self.H, self.FF), ("down_proj", self.FF, self.H)]):
        p_base = base_l + pi * per_proj_bytes
        tr_va = p_base
        su_va = tr_va + align256(self.NE * tr_b)
        sv_va = su_va + align256(self.NE * K * 2)
        self.layers[l][f"moe_{pname}"] = (tr_va, su_va, sv_va, K, N, stride_u16, 3)
        su_len, sv_len = K * 2, N * 2
        fds_s, foffs_s, lens_s, doffs_s = [], [], [], []
        for e in range(self.NE):
          ep = f"{lp}.{e}.{pname}"
          for suf, d_off in [(".suh", e * su_len), (".svh", align256(self.NE * su_len) + e * sv_len)]:
            fn, meta = self.st.info(ep + suf)
            s, ee = meta["data_offsets"]
            fds_s.append(self.st.files[fn].fileno()); foffs_s.append(self.st.data_off[fn] + s)
            lens_s.append(ee - s); doffs_s.append(d_off)
        jobs.append((su_va, align256(self.NE * su_len) + align256(self.NE * sv_len),
                     np.asarray(fds_s, dtype=np.int32), np.asarray(foffs_s, dtype=np.uint64),
                     np.asarray(lens_s, dtype=np.uint64), np.asarray(doffs_s, dtype=np.uint64)))
        for e0 in range(0, self.NE, 64):
          fds_t, foffs_t, lens_t, doffs_t = [], [], [], []
          for de in range(64):
            fn, meta = self.st.info(f"{lp}.{e0 + de}.{pname}.trellis")
            s, ee = meta["data_offsets"]
            fds_t.append(self.st.files[fn].fileno()); foffs_t.append(self.st.data_off[fn] + s)
            lens_t.append(ee - s); doffs_t.append(de * tr_b)
          jobs.append((tr_va + e0 * tr_b, 64 * tr_b,
                       np.asarray(fds_t, dtype=np.int32), np.asarray(foffs_t, dtype=np.uint64),
                       np.asarray(lens_t, dtype=np.uint64), np.asarray(doffs_t, dtype=np.uint64)))

    bufs = [np.empty(64 * tr_b, dtype=np.uint8), np.empty(64 * tr_b, dtype=np.uint8)]
    def _fill(bi, job):
      va, sz, fds, foffs, lens, doffs = job
      self.host.pread_gather(fds, bufs[bi], foffs, lens, doffs)
      return va, memoryview(bufs[bi])[:sz]

    with ThreadPoolExecutor(max_workers=1) as pool:
      fut = pool.submit(_fill, 0, jobs[0])
      for ji in range(len(jobs)):
        va, mv = fut.result()
        if ji + 1 < len(jobs):
          fut = pool.submit(_fill, (ji + 1) & 1, jobs[ji + 1])
        self.ctx.ace.h2d(va, mv)
    self.ctx.synchronize()
    print(f"[Agent-Venus-35BA3B] Streamed 10,240 experts in {time.perf_counter()-t1:.1f}s!", flush=True)

  def _load_mtp_weights(self):
    if not self.has_mtp:
      self.mtp_w_bytes = 0
      self.mtp = None
      return
    t0 = time.perf_counter()
    mp = "mtp.layers.0"
    mtp_moe_bits = self._detect_bits(f"{mp}.mlp.experts.0.gate_proj")
    tr_b = 128 * 32 * (16 * mtp_moe_bits) * 2
    stride_u16 = tr_b // 2

    tot, lay = 0, {}
    def res(tag, nb):
      nonlocal tot
      off = tot; tot += align256(nb); lay[tag] = (off, nb); return off

    def res_exl3(tag, prefix):
      for suf in (".trellis", ".suh", ".svh"):
        _, m = self.st.info(prefix + suf)
        res(tag + suf, m["data_offsets"][1] - m["data_offsets"][0])

    def res_hc(tag, has_inject):
      res(tag + ".norm", self.HC_DIM * 2)
      res(tag + ".down.i8", self.HC_R * self.HC_DIM); res(tag + ".down.sc", self.HC_R * 2)
      res(tag + ".up.i8", self.HC_DIM * self.HC_R);   res(tag + ".up.sc", self.HC_DIM * 2)
      if has_inject:
        res(tag + ".inject", self.HC_M * self.HC_DIM * 2)

    res("pre_enorm", self.H * 2)
    res("pre_hnorm", self.HC_DIM * 2)
    res_exl3("fc_emb", "mtp.fc_embedding")
    res_exl3("fc_hid", "mtp.fc_hidden")
    res_hc("ahc", True)
    res_hc("mhc", True)
    res_hc("final_hc", False)
    res_exl3("qsa.q",   f"{mp}.self_attn.q_proj")
    res_exl3("qsa.k",   f"{mp}.self_attn.k_proj")
    res_exl3("qsa.v",   f"{mp}.self_attn.v_proj")
    res_exl3("qsa.o",   f"{mp}.self_attn.o_proj")
    res_exl3("qsa.iqk", f"{mp}.self_attn.indexer.index_qk_proj")
    res("qsa.qnorm", self.QSA_HD * 2); res("qsa.knorm", self.QSA_HD * 2)
    res("qsa.iqln",  self.IDX_HD * 2); res("qsa.ikln",  self.IDX_HD * 2)
    res("router", self.NE * self.H * 2)
    res("sh_gate_w", self.H * 2)
    res_exl3("sh.gate", f"{mp}.mlp.shared_expert.gate_proj")
    res_exl3("sh.up",   f"{mp}.mlp.shared_expert.up_proj")
    res_exl3("sh.down", f"{mp}.mlp.shared_expert.down_proj")

    # Reserve 3x256 routed experts directly in same slab
    moe_base_off = tot
    per_proj_bytes = align256(self.NE * tr_b) + align256(self.NE * 2048 * 2) + align256(self.NE * 512 * 2)
    tot += 3 * per_proj_bytes

    self.mtp_w_bytes = tot
    self.d_mtp_w = self.ctx.malloc(tot)
    stage, stage_base = bytearray(), 0
    STAGE_MAX = 32 * 1024 * 1024
    def flush():
      nonlocal stage, stage_base
      if stage:
        self.ctx.write_vram(self.d_mtp_w + stage_base, bytes(stage))
        stage_base += len(stage); stage = bytearray()
    def emit(tag, raw: bytes):
      nonlocal stage, stage_base
      off, nb = lay[tag]
      assert len(raw) == nb and off == stage_base + len(stage), f"mtp.{tag}"
      pad = align256(nb) - nb
      if len(stage) + nb + pad > STAGE_MAX and stage: flush()
      stage.extend(raw)
      if pad: stage.extend(bytes(pad))
    def emit_exl3(tag, prefix, K, N):
      bits = self._detect_bits(prefix)
      for suf in (".trellis", ".suh", ".svh"):
        raw, _, _ = self.st.read_bytes(prefix + suf)
        emit(tag + suf, raw)
      return (self.d_mtp_w + lay[tag + ".trellis"][0],
              self.d_mtp_w + lay[tag + ".suh"][0],
              self.d_mtp_w + lay[tag + ".svh"][0], K, N, bits)
    def emit_hc(tag, prefix, has_inject):
      nw, nt, _ = self.st.read_bytes(f"{prefix}.hc_norm.weight")
      emit(tag + ".norm", bf16_bytes_to_f16_bytes(nw) if nt == "BF16" else nw)
      dw, dt, _ = self.st.read_bytes(f"{prefix}.input_mix_weight_down.weight")
      di8, dsc = self.host.quantize_w8(dw, self.HC_R, self.HC_DIM, dt == "BF16")
      emit(tag + ".down.i8", di8); emit(tag + ".down.sc", dsc)
      uw, ut, _ = self.st.read_bytes(f"{prefix}.input_mix_weight_up.weight")
      ui8, usc = self.host.quantize_w8(uw, self.HC_DIM, self.HC_R, ut == "BF16")
      emit(tag + ".up.i8", ui8); emit(tag + ".up.sc", usc)
      inj_va = 0
      if has_inject:
        iw, it, _ = self.st.read_bytes(f"{prefix}.block_inject_weight.weight")
        emit(tag + ".inject", bf16_bytes_to_f16_bytes(iw) if it == "BF16" else iw)
        inj_va = self.d_mtp_w + lay[tag + ".inject"][0]
      return {
        "norm": self.d_mtp_w + lay[tag + ".norm"][0],
        "down_i8": self.d_mtp_w + lay[tag + ".down.i8"][0], "down_sc": self.d_mtp_w + lay[tag + ".down.sc"][0],
        "up_i8": self.d_mtp_w + lay[tag + ".up.i8"][0],     "up_sc": self.d_mtp_w + lay[tag + ".up.sc"][0],
        "inject": inj_va,
      }

    en_b, en_t, _ = self.st.read_bytes("mtp.pre_fc_norm_embedding.weight")
    emit("pre_enorm", f16_bytes_to_bf16_bytes(en_b) if en_t == "F16" else en_b)
    hn_b, hn_t, _ = self.st.read_bytes("mtp.pre_fc_norm_hidden.weight")
    emit("pre_hnorm", bf16_bytes_to_f16_bytes(hn_b) if hn_t == "BF16" else hn_b)
    self.mtp = {
      "pre_enorm": self.d_mtp_w + lay["pre_enorm"][0],
      "pre_hnorm": self.d_mtp_w + lay["pre_hnorm"][0],
      "fc_emb": emit_exl3("fc_emb", "mtp.fc_embedding", self.H, self.H),
      "fc_hid": emit_exl3("fc_hid", "mtp.fc_hidden",    self.H, self.H),
      "ahc": emit_hc("ahc", f"{mp}.attn_hyper_connection", True),
      "mhc": emit_hc("mhc", f"{mp}.mlp_hyper_connection", True),
      "final_hc": emit_hc("final_hc", "mtp.hyper_connection_mixer", False),
      "qsa_q":   emit_exl3("qsa.q",   f"{mp}.self_attn.q_proj", self.H, self.QSA_QG),
      "qsa_k":   emit_exl3("qsa.k",   f"{mp}.self_attn.k_proj", self.H, self.QSA_KV),
      "qsa_v":   emit_exl3("qsa.v",   f"{mp}.self_attn.v_proj", self.H, self.QSA_KV),
      "qsa_o":   emit_exl3("qsa.o",   f"{mp}.self_attn.o_proj", self.QSA_QH * self.QSA_HD, self.H),
      "qsa_iqk": emit_exl3("qsa.iqk", f"{mp}.self_attn.indexer.index_qk_proj", self.H, self.IDX_QK),
    }
    for tag, suf in [("qnorm", "q_norm.weight"), ("knorm", "k_norm.weight"),
                     ("iqln", "indexer.q_layernorm.weight"), ("ikln", "indexer.k_layernorm.weight")]:
      rb, dt, _ = self.st.read_bytes(f"{mp}.self_attn.{suf}")
      emit(f"qsa.{tag}", f16_bytes_to_bf16_bytes(rb) if dt == "F16" else rb)
      self.mtp[f"qsa_{tag}"] = self.d_mtp_w + lay[f"qsa.{tag}"][0]
    rt_b, rt_t, _ = self.st.read_bytes(f"{mp}.mlp.gate.weight")
    emit("router", bf16_bytes_to_f16_bytes(rt_b) if rt_t == "BF16" else rt_b)
    self.mtp["router"] = self.d_mtp_w + lay["router"][0]
    sg_b, sg_t, _ = self.st.read_bytes(f"{mp}.mlp.shared_expert_gate.weight")
    emit("sh_gate_w", bf16_bytes_to_f16_bytes(sg_b) if sg_t == "BF16" else sg_b)
    self.mtp["sh_gate_w"] = self.d_mtp_w + lay["sh_gate_w"][0]
    self.mtp["sh_gate"] = emit_exl3("sh.gate", f"{mp}.mlp.shared_expert.gate_proj", self.H, self.FF)
    self.mtp["sh_up"]   = emit_exl3("sh.up",   f"{mp}.mlp.shared_expert.up_proj",   self.H, self.FF)
    self.mtp["sh_down"] = emit_exl3("sh.down", f"{mp}.mlp.shared_expert.down_proj", self.FF, self.H)
    flush()

    # Stream 256 MTP routed experts (4-bit)
    buf = np.empty(64 * tr_b, dtype=np.uint8)
    for pi, (pname, K, N) in enumerate([("gate_proj", self.H, self.FF), ("up_proj", self.H, self.FF), ("down_proj", self.FF, self.H)]):
      p_base = self.d_mtp_w + moe_base_off + pi * per_proj_bytes
      tr_va = p_base
      su_va = tr_va + align256(self.NE * tr_b)
      sv_va = su_va + align256(self.NE * K * 2)
      self.mtp[f"moe_{pname}"] = (tr_va, su_va, sv_va, K, N, stride_u16, mtp_moe_bits)
      su_len, sv_len = K * 2, N * 2
      fds_s, foffs_s, lens_s, doffs_s = [], [], [], []
      for e in range(self.NE):
        ep = f"{mp}.mlp.experts.{e}.{pname}"
        for suf, d_off in [(".suh", e * su_len), (".svh", align256(self.NE * su_len) + e * sv_len)]:
          fn, meta = self.st.info(ep + suf)
          s, ee = meta["data_offsets"]
          fds_s.append(self.st.files[fn].fileno()); foffs_s.append(self.st.data_off[fn] + s)
          lens_s.append(ee - s); doffs_s.append(d_off)
      sz_s = align256(self.NE * su_len) + align256(self.NE * sv_len)
      self.host.pread_gather(np.asarray(fds_s, np.int32), buf, np.asarray(foffs_s, np.uint64),
                             np.asarray(lens_s, np.uint64), np.asarray(doffs_s, np.uint64))
      self.ctx.ace.h2d(su_va, memoryview(buf)[:sz_s])
      for e0 in range(0, self.NE, 64):
        fds_t, foffs_t, lens_t, doffs_t = [], [], [], []
        for de in range(64):
          fn, meta = self.st.info(f"{mp}.mlp.experts.{e0 + de}.{pname}.trellis")
          s, ee = meta["data_offsets"]
          fds_t.append(self.st.files[fn].fileno()); foffs_t.append(self.st.data_off[fn] + s)
          lens_t.append(ee - s); doffs_t.append(de * tr_b)
        self.host.pread_gather(np.asarray(fds_t, np.int32), buf, np.asarray(foffs_t, np.uint64),
                               np.asarray(lens_t, np.uint64), np.asarray(doffs_t, np.uint64))
        self.ctx.ace.h2d(tr_va + e0 * tr_b, memoryview(buf)[:64 * tr_b])
    self.ctx.synchronize()
    print(f"[Agent-Venus-35BA3B] Loaded built-in MTP ({mtp_moe_bits}b MoE, {tot/1048576:.1f} MiB) in {time.perf_counter()-t0:.1f}s", flush=True)

  def _load_df2_weights(self):
    if not self.has_df2:
      self.df2_w_bytes = 0
      return
    t0 = time.perf_counter()
    total, lay = 0, {}
    def res(tag, nb):
      nonlocal total
      off = total; total += align256(nb); lay[tag] = (off, nb); return off

    res("fc.i8", self.H * (5 * self.H)); res("fc.sc", self.H * 2)
    res("hidden_norm", self.H * 2)
    res("norm", self.H * 2)
    res("sel_hproj", self.DF2_SEL_RANK * self.H * 2)

    df_projs = [
      ("ac_proj", "attention_conv.kernel_projection.weight", 512, self.H),
      ("mc_proj", "mlp_conv.kernel_projection.weight",       512, self.H),
      ("q_proj",  "self_attn.q_proj.weight",                 self.H, self.H),
      ("k_proj",  "self_attn.k_proj.weight",                 256, self.H),
      ("v_proj",  "self_attn.v_proj.weight",                 256, self.H),
      ("o_proj",  "self_attn.o_proj.weight",                 self.H, self.H),
      ("gate",    "mlp.gate_proj.weight",                    self.DF2_I, self.H),
      ("up",      "mlp.up_proj.weight",                      self.DF2_I, self.H),
      ("down",    "mlp.down_proj.weight",                    self.H, self.DF2_I),
    ]
    for l in range(self.DF2_NL):
      res(f"L{l}.in_ln", self.H * 2)
      res(f"L{l}.pa_ln", self.H * 2)
      res(f"L{l}.q_norm", self.DF2_HD * 2)
      res(f"L{l}.k_norm", self.DF2_HD * 2)
      res(f"L{l}.ac_base", 4 * self.H * 2)
      res(f"L{l}.mc_base", 4 * self.H * 2)
      for ptag, _, N, K in df_projs:
        res(f"L{l}.{ptag}.i8", N * K)
        res(f"L{l}.{ptag}.sc", N * 2)

    swa_kv_b = align256(self.DF2_SWA * self.DF2_KVH * self.DF2_HD * 2)
    for l in range(self.DF2_NL):
      res(f"L{l}.k_ring", swa_kv_b)
      res(f"L{l}.v_ring", swa_kv_b)

    self.df2_w_bytes = total
    self.d_df2_w = self.ctx.malloc(total)
    stage, stage_base = bytearray(), 0
    STAGE_MAX = 32 * 1024 * 1024
    def flush():
      nonlocal stage, stage_base
      if stage:
        self.ctx.write_vram(self.d_df2_w + stage_base, bytes(stage))
        stage_base += len(stage); stage = bytearray()
    def emit(tag, raw: bytes):
      nonlocal stage, stage_base
      off, nb = lay[tag]
      assert len(raw) == nb and off == stage_base + len(stage)
      pad = align256(nb) - nb
      if len(stage) + nb + pad > STAGE_MAX and stage: flush()
      if nb + pad > STAGE_MAX:
        flush()
        for p in range(0, nb, STAGE_MAX): self.ctx.write_vram(self.d_df2_w + off + p, raw[p:p+STAGE_MAX])
        if pad: self.ctx.write_vram(self.d_df2_w + off + nb, bytes(pad))
        stage_base = off + nb + pad
      else:
        stage.extend(raw)
        if pad: stage.extend(bytes(pad))

    def read_f16(key):
      rb, dt, _ = self.st_df2.read_bytes(key)
      return bf16_bytes_to_f16_bytes(rb) if dt == "BF16" else rb

    fc_b, fc_t, _ = self.st_df2.read_bytes("fc.weight")
    fi8, fsc = self.host.quantize_w8(fc_b, self.H, 5 * self.H, fc_t == "BF16")
    emit("fc.i8", fi8); emit("fc.sc", fsc)
    emit("hidden_norm", read_f16("hidden_norm.weight"))
    emit("norm", read_f16("norm.weight"))
    emit("sel_hproj", read_f16("candidate_selector.hidden_projection.weight"))

    self.df2 = {
      "fc": (self.d_df2_w + lay["fc.i8"][0], self.d_df2_w + lay["fc.sc"][0]),
      "hidden_norm": self.d_df2_w + lay["hidden_norm"][0],
      "norm": self.d_df2_w + lay["norm"][0],
      "sel_hproj": self.d_df2_w + lay["sel_hproj"][0],
      "layers": [],
    }
    for l in range(self.DF2_NL):
      lp = f"layers.{l}"
      emit(f"L{l}.in_ln",   read_f16(f"{lp}.input_layernorm.weight"))
      emit(f"L{l}.pa_ln",   read_f16(f"{lp}.post_attention_layernorm.weight"))
      emit(f"L{l}.q_norm",  read_f16(f"{lp}.self_attn.q_norm.weight"))
      emit(f"L{l}.k_norm",  read_f16(f"{lp}.self_attn.k_norm.weight"))
      emit(f"L{l}.ac_base", read_f16(f"{lp}.attention_conv.base_kernel"))
      emit(f"L{l}.mc_base", read_f16(f"{lp}.mlp_conv.base_kernel"))
      dl = {
        "in_ln":   self.d_df2_w + lay[f"L{l}.in_ln"][0],
        "pa_ln":   self.d_df2_w + lay[f"L{l}.pa_ln"][0],
        "q_norm":  self.d_df2_w + lay[f"L{l}.q_norm"][0],
        "k_norm":  self.d_df2_w + lay[f"L{l}.k_norm"][0],
        "ac_base": self.d_df2_w + lay[f"L{l}.ac_base"][0],
        "mc_base": self.d_df2_w + lay[f"L{l}.mc_base"][0],
        "k_ring":  self.d_df2_w + lay[f"L{l}.k_ring"][0],
        "v_ring":  self.d_df2_w + lay[f"L{l}.v_ring"][0],
      }
      for ptag, ksuf, N, K in df_projs:
        rb, dt, _ = self.st_df2.read_bytes(f"{lp}.{ksuf}")
        wi8, wsc = self.host.quantize_w8(rb, N, K, dt == "BF16")
        emit(f"L{l}.{ptag}.i8", wi8); emit(f"L{l}.{ptag}.sc", wsc)
        dl[ptag] = (self.d_df2_w + lay[f"L{l}.{ptag}.i8"][0], self.d_df2_w + lay[f"L{l}.{ptag}.sc"][0])
      self.df2["layers"].append(dl)
    flush()
    self.ctx.synchronize()
    print(f"[Agent-Venus-35BA3B] Loaded DFlash-2 W8A8 + SWA-2048 ({total/1048576:.1f} MiB) in {time.perf_counter()-t0:.1f}s", flush=True)

  def _alloc_kv_and_state(self):
    kb, vb = (4, 4) if self.kv_mode == "q4" else (3, 2)
    n_qsa = sum(1 for x in self.layer_types if x)
    n_gdn = self.NL - n_qsa
    assert n_qsa == 10 and n_gdn == 30

    tot, off = 0, {}
    def res(tag, nb):
      nonlocal tot
      o = tot; tot += align256(nb); off[tag] = o; return o

    res("ple_cs", 9 * self.HC_DIM * 4)
    for g in range(n_gdn):
      res(f"gdn_cs_{g}", 3 * self.GDN_QKV * 4)
      res(f"gdn_S_{g}",  self.GDN_VH * 128 * 128 * 4)
    if self.has_mtp:
      res("mtp_h_prev", self.HC_DIM * 4)
    self.state_zero_bytes = tot

    kb_sz = align256(self.max_blocks * self.QSA_KVH * blk4_bytes(kb))
    vb_sz = align256(self.max_blocks * self.QSA_KVH * blk4_bytes(vb))
    sk_sz = align256(self.n_sinks * self.QSA_KVH * self.QSA_HD * 2)
    rc_sz = align256(256 * self.QSA_KVH * self.QSA_HD * 2)
    ir_sz = align256(1024 * self.IDX_HD * 2)
    ip_sz = align256(self.max_blocks * self.IDX_HD * 2)
    self.qsa_rc_bytes = rc_sz
    self.qsa_ir_bytes = ir_sz
    for q in range(n_qsa):
      res(f"qsa_kb_{q}", kb_sz); res(f"qsa_vb_{q}", vb_sz)
      res(f"qsa_ks_{q}", sk_sz); res(f"qsa_vs_{q}", sk_sz)
      res(f"qsa_kr_{q}", rc_sz); res(f"qsa_vr_{q}", rc_sz)
      res(f"qsa_ir_{q}", ir_sz); res(f"qsa_ip_{q}", ip_sz)

    # MTP 11th QSA KV uses compact K3V2 (112 MiB @ 256K) while keeping all 10 trunk QSA layers full Q4!
    if self.has_mtp:
      mkb_sz = align256(self.max_blocks * self.QSA_KVH * blk4_bytes(3))
      mvb_sz = align256(self.max_blocks * self.QSA_KVH * blk4_bytes(2))
      res("mtp_kb", mkb_sz); res("mtp_vb", mvb_sz)
      res("mtp_ks", sk_sz);  res("mtp_vs", sk_sz)
      res("mtp_kr", rc_sz);  res("mtp_vr", rc_sz)
      res("mtp_ir", ir_sz);  res("mtp_ip", ip_sz)

    self.kv_state_bytes = tot
    self.d_kv_state = self.ctx.malloc(tot)
    self.d_ple_cs = self.d_kv_state + off["ple_cs"]
    self.gdn_cs = [self.d_kv_state + off[f"gdn_cs_{g}"] for g in range(n_gdn)]
    self.gdn_S  = [self.d_kv_state + off[f"gdn_S_{g}"]  for g in range(n_gdn)]
    self.d_mtp_h_prev = (self.d_kv_state + off["mtp_h_prev"]) if self.has_mtp else 0
    self.qsa_kv = [{
      "kb": self.d_kv_state + off[f"qsa_kb_{q}"], "vb": self.d_kv_state + off[f"qsa_vb_{q}"],
      "ks": self.d_kv_state + off[f"qsa_ks_{q}"], "vs": self.d_kv_state + off[f"qsa_vs_{q}"],
      "kr": self.d_kv_state + off[f"qsa_kr_{q}"], "vr": self.d_kv_state + off[f"qsa_vr_{q}"],
      "ir": self.d_kv_state + off[f"qsa_ir_{q}"], "ip": self.d_kv_state + off[f"qsa_ip_{q}"],
    } for q in range(n_qsa)]
    self.mtp_kv = ({
      "kb": self.d_kv_state + off["mtp_kb"], "vb": self.d_kv_state + off["mtp_vb"],
      "ks": self.d_kv_state + off["mtp_ks"], "vs": self.d_kv_state + off["mtp_vs"],
      "kr": self.d_kv_state + off["mtp_kr"], "vr": self.d_kv_state + off["mtp_vr"],
      "ir": self.d_kv_state + off["mtp_ir"], "ip": self.d_kv_state + off["mtp_ip"],
    } if self.has_mtp else None)

  def _alloc_scratch(self):
    M = max(self.prefill_chunk, 256)
    tot, off = 0, {}
    def res(tag, nb):
      nonlocal tot
      o = tot; tot += align256(nb); off[tag] = o; return o

    res("emb_ple",   2 * M * self.H * 2)
    res("ple_i8",    M * self.H)
    res("ple_xsc",   M * 4)
    res("ple_key",   M * self.HC_DIM * 4)
    res("ple_val",   M * self.H * 4)
    res("ple_gated", M * self.HC_DIM * 4)
    res("ple_nc",    M * self.HC_DIM * 4)
    res("ple_rep_nc",8 * self.HC_DIM * 4)

    res("streams",    M * self.HC_DIM * 4)
    res("normed_f16", M * self.HC_DIM * 2)
    res("normed_i8",  M * self.HC_DIM)
    res("normed_xsc", M * 4)
    res("hc_t256",    4 * M * self.HC_R * 4)
    res("hc_t256_i8", M * self.HC_R)
    res("hc_t256_sc", M * 4)
    res("hc_post4",   M * self.HC_M * 4)
    res("x_mixed",    M * self.H * 2)
    res("y_sub",      M * self.H * 4)

    res("gdn_qkv_raw", M * self.GDN_QKV * 4)
    res("gdn_qkv",     M * self.GDN_QKV * 4)
    res("gdn_z",       M * self.GDN_V * 4)
    res("gdn_a",       M * self.GDN_VH * 4)
    res("gdn_b",       M * self.GDN_VH * 4)
    res("gdn_out_raw", M * self.GDN_V * 4)
    res("gdn_out_f16", M * self.GDN_V * 2)
    for g in range(30):
      res(f"rep_qkv_raw_{g}", 8 * self.GDN_QKV * 4)
      res(f"rep_qkv_sil_{g}", 8 * self.GDN_QKV * 4)
      res(f"rep_a_{g}",       8 * self.GDN_VH * 4)
      res(f"rep_b_{g}",       8 * self.GDN_VH * 4)

    res("qsa_qg",      M * self.QSA_QG * 4)
    res("qsa_k",       M * self.QSA_KV * 4)
    res("qsa_v",       M * self.QSA_KV * 4)
    res("qsa_iqk",     M * self.IDX_QK * 4)
    res("qsa_qh32",    M * self.QSA_QH * self.QSA_HD * 2)
    res("qsa_gate",    M * self.QSA_QH * self.QSA_HD * 2)
    res("qsa_iq",      M * self.IDX_QH * self.IDX_HD * 2)
    res("qsa_scores",  M * self.max_blocks * 2)
    res("qsa_sel",     M * 512 * 4)
    # M<=8 uses splits=8 (8*16*8*256*4 = 1 MiB); M=16 uses splits=4; M>=64 uses splits=1 (256*16*1*256*4 = 4 MiB)!
    res("qsa_part_o",  max(M, 64) * self.QSA_QH * 1 * self.QSA_HD * 4)
    res("qsa_part_ml", max(M, 64) * self.QSA_QH * 8 * 2 * 4)
    res("qsa_o_f16",   M * self.QSA_QH * self.QSA_HD * 2)

    res("rt_logits", M * self.NE * 4)
    res("topk_ids",  M * self.TOPK * 4)
    res("topk_ws",   M * self.TOPK * 4)
    res("grp_meta",  (1 + 3 * QW4_MAX_GRPS + 2048) * 4)
    res("sh_gate_s", M * 4)
    res("sh_g",      M * self.FF * 2)
    res("sh_u",      M * self.FF * 2)
    res("sh_act",    M * self.FF * 2)
    res("sh_y",      M * self.H * 4)
    res("moe_g",     M * self.TOPK * self.FF * 2)
    res("moe_u",     M * self.TOPK * self.FF * 2)
    res("moe_act",   M * self.TOPK * self.FF * 2)
    res("moe_y",     M * self.TOPK * self.H * 4)

    res("logits",    8 * self.VOCAB * 4)
    res("locks",     32 * 1024 * 1024)

    # MTP scratch (only ~18 MiB even at M=256!)
    if self.has_mtp:
      res("mtp_h_save",  M * self.HC_DIM * 4)
      res("mtp_enorm",   M * self.H * 2)
      res("mtp_hnorm",   M * self.HC_DIM * 2)
      res("mtp_fe",      M * self.H * 4)
      res("mtp_fh",      M * self.HC_DIM * 4)
      res("mtp_streams", M * self.HC_DIM * 4)
      res("mtp_emb1",    self.H * 2)

    # DFlash-2 scratch
    res("df2_taps",    M * 5 * self.H * 2)
    res("df2_taps_i8", M * 5 * self.H)
    res("df2_taps_sc", M * 4)
    res("df2_ctx_f32", M * self.H * 4)
    res("df2_ctx_f16", M * self.H * 2)
    res("df2_ctx_i8",  M * self.H)
    res("df2_ctx_sc",  M * 4)
    res("df2_emb",     8 * self.H * 2)
    res("df2_res",     8 * self.H * 4)
    res("df2_h16",     8 * self.H * 2)
    res("df2_hi8",     8 * self.H)
    res("df2_hsc",     8 * 4)
    res("df2_h16_b",   8 * self.H * 2)
    res("df2_coef",    8 * 512 * 4)
    res("df2_q",       8 * self.H * 4)
    res("df2_k",       M * 256 * 4)
    res("df2_v",       M * 256 * 4)
    res("df2_bk",      8 * 256 * 2)
    res("df2_bv",      8 * 256 * 2)
    res("df2_swa_po",  8 * 16 * 8 * 128 * 4)
    res("df2_swa_ml",  8 * 16 * 8 * 2 * 4)
    res("df2_g",       8 * self.DF2_I * 4)
    res("df2_u",       8 * self.DF2_I * 4)
    res("df2_mlp_i8",  8 * self.DF2_I)
    res("df2_mlp_sc",  8 * 4)
    res("df2_topv",    7 * 16 * 4)
    res("df2_topi",    7 * 16 * 4)
    res("df2_gate",    7 * self.DF2_SEL_RANK * 2)
    res("df2_pack",    8192)
    res("d_state_v",   256)

    self.scratch_bytes = tot
    self.d_scratch = self.ctx.malloc(tot)
    self.s = {k: self.d_scratch + o for k, o in off.items()}
    self.ctx.write_vram(self.s["locks"], bytes(65536))

    self.d_io_va, self.d_io_off = self.ctx.mapped_alloc(16384)
    self.d_state = self.s["d_state_v"]
    self.d_out_ids = self.d_io_va + 64
    self.d_df2_bar1 = self.d_io_va + 128
    self.d_topk32_vals = self.d_io_va + 8192
    self.d_topk32_ids  = self.d_io_va + 8192 + 128

  def reset_state(self):
    n_u32 = self.state_zero_bytes // 4
    self.ctx.launch(self.k_zero_u32, ((n_u32 + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQ", self.d_kv_state, n_u32))
    self.ctx.synchronize()
    self.host.reset_slot(0)
    self.pos = 0
    self.df2_ctx_len = 0

  def _set_state(self, pos: int, df2_ctx_pos: int = 0, n_acc: int = 0, h_idx: int = 0):
    self.ctx.ace.h2d(self.d_state, struct.pack("<iiii", pos, df2_ctx_pos, n_acc, h_idx))

  def _read_out_ids(self, count: int) -> tuple[int, ...]:
    return struct.unpack(f"<{count}i", bytes(self.ctx.mapped_mv[self.d_io_off + 64 : self.d_io_off + 64 + count * 4]))

  def _launch_chained_sync(self, dsts: list, payloads: list, g_va: int):
    if self.backend_name == "cuda":
      for (va, _), pl in zip(dsts, payloads):
        self.ctx.write_vram(va, pl)
      self.ctx.graph_launch(g_va)
      self.ctx.synchronize()
      return
    import tinygrad.runtime.ops_nv as onv
    nvg, nvm = onv.nv_gpu, onv.nvm
    self.ctx.ace.h2d_pre(dsts)
    self.ctx.ace.h2d_go(payloads)
    ace_sem = self.ctx.ace.va + self.ctx.ace.sem_off
    acq = nvm(0, nvg.NVC56F_SEM_ADDR_LO,
              ace_sem & 0xffffffff, ace_sem >> 32,
              self.ctx.ace.sem_value & 0xffffffff, 0,
              onv.nv_flags("NVC56F_SEM_EXECUTE", operation="acq_strict_geq", payload_size="32bit"))
    self.ctx._submit(acq + self.ctx._pushbuf(g_va))
    self.ctx.synchronize()

  def _launch_chained_d2h(self, dsts: list, payloads: list, g_va: int, d2h_va: int, d2h_n: int) -> bytes:
    if self.backend_name == "cuda":
      for (va, _), pl in zip(dsts, payloads):
        self.ctx.write_vram(va, pl)
      self.ctx.graph_launch(g_va)
      return self.ctx.ace.d2h(d2h_va, d2h_n)
    import tinygrad.runtime.ops_nv as onv
    nvg, nvm = onv.nv_gpu, onv.nvm
    want = self.ctx.sem_value + 1
    self.ctx.ace.h2d_pre(dsts, nxt=(d2h_va, d2h_n, self.ctx.sem_va, want))
    self.ctx.ace.h2d_go(payloads)
    ace_sem = self.ctx.ace.va + self.ctx.ace.sem_off
    acq = nvm(0, nvg.NVC56F_SEM_ADDR_LO,
              ace_sem & 0xffffffff, ace_sem >> 32,
              (self.ctx.ace.sem_value - 1) & 0xffffffff, 0,
              onv.nv_flags("NVC56F_SEM_EXECUTE", operation="acq_strict_geq", payload_size="32bit"))
    self.ctx._submit(acq + self.ctx._pushbuf(g_va))
    self.ctx.ace.d2h_release()
    return bytes(self.ctx.ace.d2h_collect(timeout=20000))

  def _exl3_dense(self, proj, d_A, d_C, M, fp32_out: bool, ksplit: int = 0):
    va_tr, va_su, va_sv, K, N, bits = proj
    if M >= 32 and (N % 128 == 0) and (bits, fp32_out) in self.k_dense_m64:
      k = self.k_dense_m64[(bits, fp32_out)]
      smem = 64 * 128 * 2 + 2 * 4 * 8 * (16 * bits // 8) * 16
      self.ctx.launch(k, ((N // 128) * ((M + 63) // 64), 1, 1), (256, 1, 1), smem,
                      struct.pack("<QQQiii4xQQ", d_A, va_tr, d_C, M, K, N, va_su, va_sv))
      return

    use_tn256 = (
      fp32_out
      and (bits, True, 256) in self.k_dense_mtile
      and (N >= 16384 or (N >= 4096 and (N % 256 == 0)))
    )
    tn = 256 if use_tn256 else 128
    k = self.k_dense_mtile[(bits, fp32_out, tn)]
    smem = exl3_smem_bytes(tn, bits, False)
    if ksplit > 0:
      ks = ksplit if M <= 16 else 1
    elif M <= 16:
      if N >= 16384: ks = 1
      elif N <= 640 and K >= 2048: ks = 8
      elif N == 2048 and K >= 4096: ks = 4
      elif N == 2048 and K == 512: ks = 2
      elif tn == 256 and N == 4096: ks = 2
      else: ks = 1
    else:
      ks = 1
    self.ctx.launch(k, ((N // tn) * ((M + 15) // 16), 1, ks), (128, 1, 1), smem,
                    struct.pack("<QQQiii4xQQQ", d_A, va_tr, d_C, M, K, N, self.s["locks"], va_su, va_sv))

  def _w8a8(self, w_pair, d_xi8, d_xsc, d_C, M, K, N, scale: float = 1.0, act: int = 0, out_f16: int = 0, k_slices: int = 1):
    w_i8, w_sc = w_pair
    if M >= 17 and (N % 32 == 0) and (K % 64 == 0):
      self.ctx.launch(self.k_w8a8_m32n32, (N // 32, (M + 31) // 32, k_slices), (128, 1, 1), 0,
                      struct.pack("<QQQQQiiifii", d_xi8, d_xsc, w_i8, w_sc, d_C, M, K, N, scale, act, out_f16))
    elif M <= 16 and (N % 16 == 0) and ((N // 16) * k_slices >= 32):
      self.ctx.launch(self.k_w8a8_n16, (N // 16, (M + 15) // 16, k_slices), (128, 1, 1), 0,
                      struct.pack("<QQQQQiiifii", d_xi8, d_xsc, w_i8, w_sc, d_C, M, K, N, scale, act, out_f16))
    else:
      self.ctx.launch(self.k_w8a8, (N // 8, (M + 15) // 16, k_slices), (128, 1, 1), 0,
                      struct.pack("<QQQQQiiifii", d_xi8, d_xsc, w_i8, w_sc, d_C, M, K, N, scale, act, out_f16))

  def _f16_gemm(self, d_W, d_X, d_Y, M, K, N, scale: float = 1.0, act: int = 0, out_f16: int = 0):
    self.ctx.launch(self.k_f16_gemm, (N, (M + 7) // 8, 1), (128, 1, 1), 0,
                    struct.pack("<QQQiiifii", d_W, d_X, d_Y, M, K, N, scale, act, out_f16))

  def _emit_hc(self, hc, M, apply_y_va: int = 0, streams_va: int = 0, post4_va: int = 0):
    s = self.s
    st_va = streams_va if streams_va else s["streams"]
    p4_in = post4_va if post4_va else (s["hc_post4"] if apply_y_va else 0)
    p4_out = s["hc_post4"] if hc["inject"] else 0
    self.ctx.launch(self.k_gr_norm, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQQQQQQi", st_va, apply_y_va, p4_in,
                                hc["norm"], hc["inject"], p4_out,
                                s["normed_f16"], s["normed_i8"], s["normed_xsc"], M))
    ks_hc = 4 if M <= 16 else (2 if M >= 64 else 1)
    self._w8a8((hc["down_i8"], hc["down_sc"]), s["normed_i8"], s["normed_xsc"], s["hc_t256"],
               M, self.HC_DIM, self.HC_R, scale=0.25, act=1, out_f16=0, k_slices=ks_hc)
    self.ctx.launch(self.k_gr_up_mix, (self.H // 32, (M + 15) // 16, 1), (128, 1, 1), 0,
                    struct.pack("<QQQQQii", hc["up_i8"], hc["up_sc"], s["hc_t256"],
                                s["normed_f16"], s["x_mixed"], M, ks_hc))

  def _emit_ple(self, M: int, write_cs: int, ple_emb_va: int):
    s = self.s
    self.ctx.launch(self.k_q_f16_i8, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQii", ple_emb_va, s["ple_i8"], s["ple_xsc"], M, self.H))
    self._w8a8((self.ple["key_i8"], self.ple["key_sc"]), s["ple_i8"], s["ple_xsc"], s["ple_key"], M, self.H, self.HC_DIM)
    self._w8a8((self.ple["val_i8"], self.ple["val_sc"]), s["ple_i8"], s["ple_xsc"], s["ple_val"], M, self.H, self.H)
    nc_dst = s["ple_nc"] if write_cs else s["ple_rep_nc"]
    self.ctx.launch(self.k_ple_gn, (self.HC_M, M, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQQQQQi", s["streams"], s["ple_key"], s["ple_val"],
                                self.ple["norm_key"], self.ple["norm_query"], self.ple["norm_conv"],
                                s["ple_gated"], nc_dst, M))
    self.ctx.launch(self.k_ple_conv, (self.HC_DIM // 128, 1, 1), (128, 1, 1), 0,
                    struct.pack("<QQQQQii", s["ple_gated"], nc_dst, self.d_ple_cs, self.ple["conv1d"],
                                s["streams"], M, write_cs))

  def _emit_moe_layer(self, ld: dict, M: int, streams_va: int, write_to_streams: bool = False):
    s = self.s
    self.ctx.launch(self.k_rt_shg, (257, (M + 7) // 8, 1), (128, 1, 1), 0,
                    struct.pack("<QQQQQi", ld["router"], ld["sh_gate_w"], s["x_mixed"], s["rt_logits"], s["sh_gate_s"], M))
    self.ctx.launch(self.k_router, (M, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQi", s["rt_logits"], s["topk_ids"], s["topk_ws"], M))

    self._exl3_dense(ld["sh_gate"], s["x_mixed"], s["sh_g"], M, fp32_out=False)
    self._exl3_dense(ld["sh_up"],   s["x_mixed"], s["sh_u"], M, fp32_out=False)
    n_sh = M * self.FF
    self.ctx.launch(self.k_swiglu, ((n_sh + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQi", s["sh_g"], s["sh_u"], s["sh_act"], n_sh))
    self._exl3_dense(ld["sh_down"], s["sh_act"], s["sh_y"], M, fp32_out=True)

    moe_bits = ld["moe_gate_proj"][6]
    smem_128 = exl3_smem_bytes(128, moe_bits, False)
    smem_256 = exl3_smem_bytes(256, moe_bits, False)
    if M == 1:
      k_gu = self.k_moe_m1[(moe_bits, False, 128)]
      k_dn = self.k_moe_m1[(moe_bits, True, 256)]
      for proj_key, c_va in [("moe_gate_proj", s["moe_g"]), ("moe_up_proj", s["moe_u"])]:
        tr, su, sv, K, N, su16, _ = ld[proj_key]
        self.ctx.launch(k_gu, ((N // 128) * self.TOPK, 1, 1), (128, 1, 1), smem_128,
                        struct.pack("<QQQQiiiiQQQQ", s["x_mixed"], tr, c_va, s["topk_ids"], self.TOPK, 0, K, N, su16, s["locks"], su, sv))
      n_re = self.TOPK * self.FF
      self.ctx.launch(self.k_swiglu, ((n_re + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", s["moe_g"], s["moe_u"], s["moe_act"], n_re))
      tr, su, sv, K, N, su16, _ = ld["moe_down_proj"]
      self.ctx.launch(k_dn, ((N // 256) * self.TOPK, 1, 1), (128, 1, 1), smem_256,
                      struct.pack("<QQQQiiiiQQQQ", s["moe_act"], tr, s["moe_y"], s["topk_ids"], self.TOPK, 1, K, N, su16, s["locks"], su, sv))
    else:
      max_grps = min(QW4_MAX_GRPS, M * self.TOPK)
      self.ctx.launch(self.k_moe_group, (1, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQi", s["topk_ids"], s["grp_meta"], M * self.TOPK))
      k_gu = self.k_moe_grp[(moe_bits, False, 256)]
      k_dn = self.k_moe_grp[(moe_bits, True, 256)]
      for proj_key, c_va in [("moe_gate_proj", s["moe_g"]), ("moe_up_proj", s["moe_u"])]:
        tr, su, sv, K, N, su16, _ = ld[proj_key]
        self.ctx.launch(k_gu, ((N // 256) * max_grps, 1, 1), (128, 1, 1), smem_256,
                        struct.pack("<QQQQiiiiQQQQ", s["x_mixed"], tr, c_va, s["grp_meta"], self.TOPK, 0, K, N, su16, s["locks"], su, sv))
      n_re = M * self.TOPK * self.FF
      self.ctx.launch(self.k_swiglu, ((n_re + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", s["moe_g"], s["moe_u"], s["moe_act"], n_re))
      tr, su, sv, K, N, su16, _ = ld["moe_down_proj"]
      self.ctx.launch(k_dn, ((N // 256) * max_grps, 1, 1), (128, 1, 1), smem_256,
                      struct.pack("<QQQQiiiiQQQQ", s["moe_act"], tr, s["moe_y"], s["grp_meta"], self.TOPK, 1, K, N, su16, s["locks"], su, sv))

    if write_to_streams:
      self.ctx.launch(self.k_moe_comb, (self.H // 128, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQQQi", s["moe_y"], s["topk_ws"], s["sh_y"], s["sh_gate_s"],
                                  0, streams_va, s["hc_post4"], M))
    else:
      self.ctx.launch(self.k_moe_comb, (self.H // 128, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQQQi", s["moe_y"], s["topk_ws"], s["sh_y"], s["sh_gate_s"],
                                  s["y_sub"], 0, 0, M))

  def _emit_forward(self, M: int, compute_logits: bool, write_recurrent: bool, capture_taps: bool,
                    save_mtp_h: bool = False, ev_log=None):
    s = self.s
    # Keep IDENTICAL qsa_splits=8 for all M<=8 (100% bit-exact lossless verify!), splits=4 for M=16, splits=1 for M>=64!
    qsa_splits = 8 if M <= 8 else (4 if M <= 16 else 1)
    idx_score_gx = 72 if M <= 8 else 36
    def mark(tag):
      if ev_log is not None and hasattr(self.ctx, "event_record"):
        ev_log.append((tag, self.ctx.event_record()))

    emb_va = s["emb_ple"]
    ple_va = s["emb_ple"] + M * self.H * 2
    self.ctx.launch(self.k_init_streams, (self.H // 128, M, 1), (128, 1, 1), 0,
                    struct.pack("<QQi", emb_va, s["streams"], M))
    mark("init")

    for l in range(self.NL):
      if l == 1:
        self._emit_ple(M, write_cs=1 if write_recurrent else 0, ple_emb_va=ple_va)
        mark("ple")
      ld = self.layers[l]
      self._emit_hc(ld["ahc"], M, apply_y_va=0 if l <= 1 else s["y_sub"])
      mark("hc")

      if capture_taps and l in self.DF2_TAPS:
        self.ctx.launch(self.k_df2_tap, (self.H // 128, M, 1), (128, 1, 1), 0,
                        struct.pack("<QQii", s["x_mixed"], s["df2_taps"], M, self.DF2_TAPS[l]))

      if not ld["is_qsa"]:
        gi = ld["gdn_idx"]
        qkv_out_buf = s["gdn_qkv"] if write_recurrent else s[f"rep_qkv_sil_{gi}"]
        a_buf       = s["gdn_a"]   if write_recurrent else s[f"rep_a_{gi}"]
        b_buf       = s["gdn_b"]   if write_recurrent else s[f"rep_b_{gi}"]
        rep_raw     = 0            if write_recurrent else s[f"rep_qkv_raw_{gi}"]

        self._exl3_dense(ld["gdn_qkv"], s["x_mixed"], s["gdn_qkv_raw"], M, fp32_out=True)
        self._exl3_dense(ld["gdn_z"],   s["x_mixed"], s["gdn_z"],       M, fp32_out=True)
        mark("gdn_in_exl3")
        self.ctx.launch(self.k_gdn_ab, (64, (M + 7) // 8, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQi", ld["gdn_a"], ld["gdn_b"], s["x_mixed"], a_buf, b_buf, M))
        mark("gdn_ab")
        self.ctx.launch(self.k_gdn_conv, (self.GDN_QKV // 128, 1, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQii", s["gdn_qkv_raw"], self.gdn_cs[gi], ld["gdn_conv"],
                                    qkv_out_buf, rep_raw, M, 1 if write_recurrent else 0))
        mark("gdn_conv")
        self.ctx.launch(self.k_gdn_delta, (self.GDN_VH, 4, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQii", qkv_out_buf, b_buf, a_buf, ld["gdn_dt"], ld["gdn_alog"],
                                    self.gdn_S[gi], s["gdn_out_raw"], M, 1 if write_recurrent else 0))
        mark("gdn_delta")
        self.ctx.launch(self.k_gdn_norm, (self.GDN_VH, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQi", s["gdn_out_raw"], s["gdn_z"], ld["gdn_norm"], s["gdn_out_f16"], M))
        mark("gdn_norm")
        self._exl3_dense(ld["gdn_out"], s["gdn_out_f16"], s["y_sub"], M, fp32_out=True)
        mark("gdn_out_exl3")
      else:
        qi = ld["qsa_idx"]
        kv = self.qsa_kv[qi]
        self._exl3_dense(ld["qsa_q"],   s["x_mixed"], s["qsa_qg"],  M, fp32_out=True)
        self._exl3_dense(ld["qsa_k"],   s["x_mixed"], s["qsa_k"],   M, fp32_out=True)
        self._exl3_dense(ld["qsa_v"],   s["x_mixed"], s["qsa_v"],   M, fp32_out=True)
        self._exl3_dense(ld["qsa_iqk"], s["x_mixed"], s["qsa_iqk"], M, fp32_out=True)
        mark("qsa_qkv_exl3")

        self.ctx.launch(self.k_qsa_store, (self.QSA_QH + self.QSA_KVH, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQQQQQiiif",
                                    s["qsa_qg"], s["qsa_k"], s["qsa_v"], ld["qsa_qnorm"], ld["qsa_knorm"],
                                    s["qsa_qh32"], s["qsa_gate"], kv["kb"], kv["vb"],
                                    kv["ks"], kv["vs"], kv["kr"], kv["vr"],
                                    self.d_state, M, self.n_sinks, self.n_recent, self.comp_a))
        self.ctx.launch(self.k_idx_qk, (self.IDX_QH + 1, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQi", s["qsa_iqk"], ld["qsa_iqln"], s["qsa_iq"], kv["ir"], self.d_state, M))
        self.ctx.launch(self.k_idx_pool, ((M + 3) // 4 + 1, 1, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQi", kv["ir"], ld["qsa_ikln"], kv["ip"], self.d_state, M))
        mark("qsa_store_pool")
        self.ctx.launch(self.k_idx_score, (idx_score_gx, (M + 7) // 8, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQii", s["qsa_iq"], kv["ip"], s["qsa_scores"], self.d_state, M, self.max_blocks))
        mark("qsa_idx_score")
        self.ctx.launch(self.k_idx_sel, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQii", s["qsa_scores"], s["qsa_sel"], self.d_state, M, self.max_blocks))
        mark("qsa_idx_sel")
        self.ctx.launch(self.k_qsa_attn, (self.QSA_KVH, M, qsa_splits), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQQiiiifi",
                                    s["qsa_qh32"], kv["kb"], kv["vb"], kv["ks"], kv["vs"], kv["kr"], kv["vr"],
                                    s["qsa_sel"], s["qsa_part_o"], s["qsa_part_ml"], self.d_state,
                                    M, qsa_splits, self.n_sinks, self.n_recent, self.comp_a, 1))
        self.ctx.launch(self.k_qsa_red, (self.QSA_QH, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQii", s["qsa_part_o"], s["qsa_part_ml"], s["qsa_gate"], s["qsa_o_f16"], M, qsa_splits))
        mark("qsa_attn_red")
        self._exl3_dense(ld["qsa_o"], s["qsa_o_f16"], s["y_sub"], M, fp32_out=True)
        mark("qsa_o_exl3")

      self._emit_hc(ld["mhc"], M, apply_y_va=s["y_sub"])
      mark("hc")
      self._emit_moe_layer(ld, M, s["streams"], write_to_streams=(l == 0))
      mark("moe_total")

    # Save exact pre-collapse 8192-wide stream stack for MTP BEFORE final_hc overwrites streams!
    if save_mtp_h and self.has_mtp:
      self.ctx.launch(self.k_mtp_save_h, (self.H // 128, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQi", s["streams"], s["y_sub"], s["hc_post4"], s["mtp_h_save"], M))

    if compute_logits:
      if M > 8:
        self._emit_hc(self.final_hc, 1,
                      apply_y_va=s["y_sub"] + (M - 1) * self.H * 4,
                      streams_va=s["streams"] + (M - 1) * self.HC_DIM * 4,
                      post4_va=s["hc_post4"] + (M - 1) * self.HC_M * 4)
        mark("hc")
        self._exl3_dense(self.lm_head, s["x_mixed"], s["logits"], 1, fp32_out=True, ksplit=1)
        self.ctx.launch(self.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQii", s["logits"], self.d_out_ids, 1, self.VOCAB))
        mark("lm_head")
      else:
        self._emit_hc(self.final_hc, M, apply_y_va=s["y_sub"])
        mark("hc")
        self._exl3_dense(self.lm_head, s["x_mixed"], s["logits"], M, fp32_out=True, ksplit=1)
        self.ctx.launch(self.k_argmax, (M, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQii", s["logits"], self.d_out_ids, M, self.VOCAB))
        mark("lm_head")

  # --------------------------------------------------------------------------
  # Built-in Ant-Group Fine-Tuned Multi-Token Prediction (mtp.layers.0)
  # --------------------------------------------------------------------------
  def _emit_mtp_kv_only(self, M: int, emb_va: int, h_cur_va: int, mode: int):
    """Update MTP K3V2 KV + indexer cache for M tokens (no QSA attn/MoE/lm_head!)."""
    s, mtp, kv = self.s, self.mtp, self.mtp_kv
    self.ctx.launch(self.k_mtp_norms, (2, M, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQQQQQii", emb_va, self.d_mtp_h_prev, h_cur_va,
                                mtp["pre_enorm"], mtp["pre_hnorm"],
                                s["mtp_enorm"], s["mtp_hnorm"], self.d_state, M, mode))
    self._exl3_dense(mtp["fc_emb"], s["mtp_enorm"], s["mtp_fe"], M, fp32_out=True)
    self._exl3_dense(mtp["fc_hid"], s["mtp_hnorm"], s["mtp_fh"], M * 4, fp32_out=True)
    self.ctx.launch(self.k_mtp_add_eh, (self.H // 128, M, 1), (128, 1, 1), 0,
                    struct.pack("<QQQi", s["mtp_fe"], s["mtp_fh"], s["mtp_streams"], M))
    self._emit_hc(mtp["ahc"], M, apply_y_va=0, streams_va=s["mtp_streams"])
    self._exl3_dense(mtp["qsa_q"],   s["x_mixed"], s["qsa_qg"],  M, fp32_out=True)
    self._exl3_dense(mtp["qsa_k"],   s["x_mixed"], s["qsa_k"],   M, fp32_out=True)
    self._exl3_dense(mtp["qsa_v"],   s["x_mixed"], s["qsa_v"],   M, fp32_out=True)
    self._exl3_dense(mtp["qsa_iqk"], s["x_mixed"], s["qsa_iqk"], M, fp32_out=True)
    self.ctx.launch(self.k_qsa_store_k3v2, (self.QSA_QH + self.QSA_KVH, M, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQQQQQQQQQQQiiif",
                                s["qsa_qg"], s["qsa_k"], s["qsa_v"], mtp["qsa_qnorm"], mtp["qsa_knorm"],
                                s["qsa_qh32"], s["qsa_gate"], kv["kb"], kv["vb"],
                                kv["ks"], kv["vs"], kv["kr"], kv["vr"],
                                self.d_state, M, self.n_sinks, self.n_recent, 0.55))
    self.ctx.launch(self.k_idx_qk, (self.IDX_QH + 1, M, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQQi", s["qsa_iqk"], mtp["qsa_iqln"], s["qsa_iq"], kv["ir"], self.d_state, M))
    self.ctx.launch(self.k_idx_pool, ((M + 3) // 4 + 1, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQi", kv["ir"], mtp["qsa_ikln"], kv["ip"], self.d_state, M))

  def _emit_mtp_draft_step(self, from_chain: bool, do_commit_gdn: bool = False):
    """Single MTP draft step (M=1): predicts next token into d_out_ids[0] and updates mtp_streams for chaining."""
    s, mtp, kv = self.s, self.mtp, self.mtp_kv
    if do_commit_gdn:
      self.ctx.launch(self.k_ple_commit, (self.HC_DIM // 128, 1, 1), (128, 1, 1), 0,
                      struct.pack("<QQQ", s["ple_rep_nc"], self.d_ple_cs, self.d_state))
      for l in range(self.NL):
        ld = self.layers[l]
        if not ld["is_qsa"]:
          gi = ld["gdn_idx"]
          self.ctx.launch(self.k_gdn_ccommit, (self.GDN_QKV // 128, 1, 1), (128, 1, 1), 0,
                          struct.pack("<QQQ", s[f"rep_qkv_raw_{gi}"], self.gdn_cs[gi], self.d_state))
          self.ctx.launch(self.k_gdn_dcommit, (self.GDN_VH, 4, 1), (128, 1, 1), 0,
                          struct.pack("<QQQQQQQ", s[f"rep_qkv_sil_{gi}"], s[f"rep_b_{gi}"], s[f"rep_a_{gi}"],
                                      ld["gdn_dt"], ld["gdn_alog"], self.gdn_S[gi], self.d_state))

    h_src = s["mtp_streams"] if from_chain else s["mtp_h_save"]
    self.ctx.launch(self.k_mtp_norms, (2, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQQQQQii", s["mtp_emb1"], self.d_mtp_h_prev, h_src,
                                mtp["pre_enorm"], mtp["pre_hnorm"],
                                s["mtp_enorm"], s["mtp_hnorm"], self.d_state, 1, 0))
    self._exl3_dense(mtp["fc_emb"], s["mtp_enorm"], s["mtp_fe"], 1, fp32_out=True)
    self._exl3_dense(mtp["fc_hid"], s["mtp_hnorm"], s["mtp_fh"], 4, fp32_out=True)
    self.ctx.launch(self.k_mtp_add_eh, (self.H // 128, 1, 1), (128, 1, 1), 0,
                    struct.pack("<QQQi", s["mtp_fe"], s["mtp_fh"], s["mtp_streams"], 1))
    self._emit_hc(mtp["ahc"], 1, apply_y_va=0, streams_va=s["mtp_streams"])

    self._exl3_dense(mtp["qsa_q"],   s["x_mixed"], s["qsa_qg"],  1, fp32_out=True)
    self._exl3_dense(mtp["qsa_k"],   s["x_mixed"], s["qsa_k"],   1, fp32_out=True)
    self._exl3_dense(mtp["qsa_v"],   s["x_mixed"], s["qsa_v"],   1, fp32_out=True)
    self._exl3_dense(mtp["qsa_iqk"], s["x_mixed"], s["qsa_iqk"], 1, fp32_out=True)
    self.ctx.launch(self.k_qsa_store_k3v2, (self.QSA_QH + self.QSA_KVH, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQQQQQQQQQQQiiif",
                                s["qsa_qg"], s["qsa_k"], s["qsa_v"], mtp["qsa_qnorm"], mtp["qsa_knorm"],
                                s["qsa_qh32"], s["qsa_gate"], kv["kb"], kv["vb"],
                                kv["ks"], kv["vs"], kv["kr"], kv["vr"],
                                self.d_state, 1, self.n_sinks, self.n_recent, 0.55))
    self.ctx.launch(self.k_idx_qk, (self.IDX_QH + 1, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQQi", s["qsa_iqk"], mtp["qsa_iqln"], s["qsa_iq"], kv["ir"], self.d_state, 1))
    self.ctx.launch(self.k_idx_pool, (2, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQi", kv["ir"], mtp["qsa_ikln"], kv["ip"], self.d_state, 1))
    self.ctx.launch(self.k_idx_score, (72, 1, 1), (128, 1, 1), 0,
                    struct.pack("<QQQQii", s["qsa_iq"], kv["ip"], s["qsa_scores"], self.d_state, 1, self.max_blocks))
    self.ctx.launch(self.k_idx_sel, (1, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQii", s["qsa_scores"], s["qsa_sel"], self.d_state, 1, self.max_blocks))
    self.ctx.launch(self.k_qsa_attn_k3v2, (self.QSA_KVH, 1, 8), (128, 1, 1), 0,
                    struct.pack("<QQQQQQQQQQQiiiifi",
                                s["qsa_qh32"], kv["kb"], kv["vb"], kv["ks"], kv["vs"], kv["kr"], kv["vr"],
                                s["qsa_sel"], s["qsa_part_o"], s["qsa_part_ml"], self.d_state,
                                1, 8, self.n_sinks, self.n_recent, 0.55, 1))
    self.ctx.launch(self.k_qsa_red, (self.QSA_QH, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQii", s["qsa_part_o"], s["qsa_part_ml"], s["qsa_gate"], s["qsa_o_f16"], 1, 8))
    self._exl3_dense(mtp["qsa_o"], s["qsa_o_f16"], s["y_sub"], 1, fp32_out=True)

    self._emit_hc(mtp["mhc"], 1, apply_y_va=s["y_sub"], streams_va=s["mtp_streams"])
    self._emit_moe_layer(mtp, 1, s["mtp_streams"], write_to_streams=True)
    # Apply mtp.final_hc (read-only on mtp_streams!) -> lm_head -> argmax -> d_out_ids[0]
    self._emit_hc(mtp["final_hc"], 1, apply_y_va=0, streams_va=s["mtp_streams"])
    self._exl3_dense(self.lm_head, s["x_mixed"], s["logits"], 1, fp32_out=True, ksplit=1)
    self.ctx.launch(self.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                    struct.pack("<QQii", s["logits"], self.d_out_ids, 1, self.VOCAB))

  # --------------------------------------------------------------------------
  # DFlash-2 Context Append + Speculative Commit + 5-Layer Parallel Draft
  # --------------------------------------------------------------------------
  def _emit_df2_ctx_append(self, M: int, ind_m: bool = False):
    s = self.s
    self.ctx.launch(self.k_q_f16_i8, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQii", s["df2_taps"], s["df2_taps_i8"], s["df2_taps_sc"], M, 5 * self.H))
    self._w8a8(self.df2["fc"], s["df2_taps_i8"], s["df2_taps_sc"], s["df2_ctx_f32"], M, 5 * self.H, self.H)
    self.ctx.launch(self.k_df2_norm, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQQii", s["df2_ctx_f32"], self.df2["hidden_norm"], s["df2_ctx_f16"],
                                s["df2_ctx_i8"], s["df2_ctx_sc"], M, 1))
    m_arg = 0 if ind_m else M
    for l in range(self.DF2_NL):
      dl = self.df2["layers"][l]
      self._w8a8(dl["k_proj"], s["df2_ctx_i8"], s["df2_ctx_sc"], s["df2_k"], M, self.H, 256)
      self._w8a8(dl["v_proj"], s["df2_ctx_i8"], s["df2_ctx_sc"], s["df2_v"], M, self.H, 256)
      self.ctx.launch(self.k_df2_qknr, (2, M, 1), (32, 1, 1), 0,
                      struct.pack("<QQQQQQQQQii", 0, s["df2_k"], s["df2_v"], 0, dl["k_norm"], 0,
                                  dl["k_ring"], dl["v_ring"], self.d_state, m_arg, 0))

  def _emit_commit_and_df2_draft(self, ev_log=None):
    s = self.s
    M = self.DF2_BLK
    def mark(tag):
      if ev_log is not None and hasattr(self.ctx, "event_record"):
        ev_log.append((tag, self.ctx.event_record()))
    self.ctx.launch(self.k_ple_commit, (self.HC_DIM // 128, 1, 1), (128, 1, 1), 0,
                    struct.pack("<QQQ", s["ple_rep_nc"], self.d_ple_cs, self.d_state))
    for l in range(self.NL):
      ld = self.layers[l]
      if not ld["is_qsa"]:
        gi = ld["gdn_idx"]
        self.ctx.launch(self.k_gdn_ccommit, (self.GDN_QKV // 128, 1, 1), (128, 1, 1), 0,
                        struct.pack("<QQQ", s[f"rep_qkv_raw_{gi}"], self.gdn_cs[gi], self.d_state))
        self.ctx.launch(self.k_gdn_dcommit, (self.GDN_VH, 4, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQ", s[f"rep_qkv_sil_{gi}"], s[f"rep_b_{gi}"], s[f"rep_a_{gi}"],
                                    ld["gdn_dt"], ld["gdn_alog"], self.gdn_S[gi], self.d_state))
    mark("commit_gdn_ple")

    self._emit_df2_ctx_append(8, ind_m=True)
    mark("df2_ctx_append")

    self.ctx.launch(self.k_df2_f16_f32, (self.H // 128, M, 1), (128, 1, 1), 0,
                    struct.pack("<QQi", s["df2_emb"], s["df2_res"], M))
    swa_splits = 8
    for l in range(self.DF2_NL):
      dl = self.df2["layers"][l]
      self.ctx.launch(self.k_df2_norm, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQii", s["df2_res"], dl["in_ln"], s["df2_h16"], s["df2_hi8"], s["df2_hsc"], M, 1))
      self._w8a8(dl["ac_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_coef"], M, self.H, 512)
      self.ctx.launch(self.k_df2_cprep, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQi", s["df2_h16"], s["df2_coef"], dl["ac_base"], s["df2_h16_b"], s["df2_hi8"], s["df2_hsc"], M))
      self._w8a8(dl["q_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_q"], M, self.H, self.H)
      self._w8a8(dl["k_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_k"], M, self.H, 256)
      self._w8a8(dl["v_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_v"], M, self.H, 256)
      self.ctx.launch(self.k_df2_qknr, (18, M, 1), (32, 1, 1), 0,
                      struct.pack("<QQQQQQQQQii", s["df2_q"], s["df2_k"], s["df2_v"], dl["q_norm"], dl["k_norm"],
                                  s["df2_q"], s["df2_bk"], s["df2_bv"], self.d_state, M, 1))
      self.ctx.launch(self.k_df2_swa, (2, M, swa_splits), (128, 1, 1), 0,
                      struct.pack("<QQQQQQQQii", s["df2_q"], dl["k_ring"], dl["v_ring"], s["df2_bk"], s["df2_bv"],
                                  s["df2_swa_po"], s["df2_swa_ml"], self.d_state, M, swa_splits))
      self.ctx.launch(self.k_df2_swared, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQii", s["df2_swa_po"], s["df2_swa_ml"], s["df2_h16_b"], s["df2_hi8"], s["df2_hsc"], M, swa_splits))
      self._w8a8(dl["o_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_q"], M, self.H, self.H)
      self.ctx.launch(self.k_df2_cfin, (self.H // 128, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQi", s["df2_q"], s["df2_coef"], dl["ac_base"], s["df2_res"], M))
      mark("df2_attn")

      self.ctx.launch(self.k_df2_norm, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQii", s["df2_res"], dl["pa_ln"], s["df2_h16"], s["df2_hi8"], s["df2_hsc"], M, 1))
      self._w8a8(dl["mc_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_coef"], M, self.H, 512)
      self.ctx.launch(self.k_df2_cprep, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQi", s["df2_h16"], s["df2_coef"], dl["mc_base"], s["df2_h16_b"], s["df2_hi8"], s["df2_hsc"], M))
      self._w8a8(dl["gate"], s["df2_hi8"], s["df2_hsc"], s["df2_g"], M, self.H, self.DF2_I)
      self._w8a8(dl["up"],   s["df2_hi8"], s["df2_hsc"], s["df2_u"], M, self.H, self.DF2_I)
      self.ctx.launch(self.k_df2_swiglu, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQii", s["df2_g"], s["df2_u"], s["df2_mlp_i8"], s["df2_mlp_sc"], M, self.DF2_I))
      self._w8a8(dl["down"], s["df2_mlp_i8"], s["df2_mlp_sc"], s["df2_q"], M, self.DF2_I, self.H)
      self.ctx.launch(self.k_df2_cfin, (self.H // 128, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQi", s["df2_q"], s["df2_coef"], dl["mc_base"], s["df2_res"], M))
      mark("df2_mlp")

    self.ctx.launch(self.k_df2_norm, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQQii", s["df2_res"], self.df2["norm"], s["df2_h16"], 0, s["df2_hsc"], M, 1))
    d_h_draft = s["df2_h16"] + self.H * 2
    self._exl3_dense(self.lm_head, d_h_draft, s["logits"], 7, fp32_out=True, ksplit=1)
    mark("df2_lm_head")
    self.ctx.launch(self.k_df2_topk16, (7, 1, 1), (512, 1, 1), 0,
                    struct.pack("<QQQi", s["logits"], s["df2_topv"], s["df2_topi"], self.VOCAB))
    self._f16_gemm(self.df2["sel_hproj"], d_h_draft, s["df2_gate"], 7, self.H, self.DF2_SEL_RANK, out_f16=1)
    self.ctx.launch(self.k_df2_packbar1, (1, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQii", s["df2_topv"], s["df2_topi"], s["df2_gate"], s["df2_pack"], 7, self.DF2_SEL_RANK))
    mark("df2_topk_pack")

  def _get_graph(self, key):
    if key in self.graphs:
      return self.graphs[key]
    assert not self.ctx.pending
    if key == "m1":
      self._emit_forward(1, compute_logits=True, write_recurrent=True,
                         capture_taps=self.has_df2, save_mtp_h=self.has_mtp)
      if self.has_df2:
        self._emit_df2_ctx_append(1, ind_m=False)
    elif key == "verify8":
      self._emit_forward(8, compute_logits=True, write_recurrent=False,
                         capture_taps=self.has_df2, save_mtp_h=self.has_mtp)
    elif isinstance(key, tuple) and key[0] == "verify":
      M_v = key[1]
      self._emit_forward(M_v, compute_logits=True, write_recurrent=False,
                         capture_taps=self.has_df2, save_mtp_h=self.has_mtp)
    elif key == "commit_draft":
      self._emit_commit_and_df2_draft()
    elif key == "commit_only":
      s = self.s
      self.ctx.launch(self.k_ple_commit, (self.HC_DIM // 128, 1, 1), (128, 1, 1), 0,
                      struct.pack("<QQQ", s["ple_rep_nc"], self.d_ple_cs, self.d_state))
      for l in range(self.NL):
        ld = self.layers[l]
        if not ld["is_qsa"]:
          gi = ld["gdn_idx"]
          self.ctx.launch(self.k_gdn_ccommit, (self.GDN_QKV // 128, 1, 1), (128, 1, 1), 0,
                          struct.pack("<QQQ", s[f"rep_qkv_raw_{gi}"], self.gdn_cs[gi], self.d_state))
          self.ctx.launch(self.k_gdn_dcommit, (self.GDN_VH, 4, 1), (128, 1, 1), 0,
                          struct.pack("<QQQQQQQ", s[f"rep_qkv_sil_{gi}"], s[f"rep_b_{gi}"], s[f"rep_a_{gi}"],
                                      ld["gdn_dt"], ld["gdn_alog"], self.gdn_S[gi], self.d_state))
    elif key == "mtp_draft0_commit":
      self._emit_mtp_draft_step(from_chain=False, do_commit_gdn=True)
    elif key == "mtp_draft0":
      self._emit_mtp_draft_step(from_chain=False, do_commit_gdn=False)
    elif key == "mtp_draft_chain":
      self._emit_mtp_draft_step(from_chain=True, do_commit_gdn=False)
    elif isinstance(key, tuple) and key[0] == "mtp_kv":
      _, M_kv, mode = key
      emb_va = self.s["emb_ple"] + (self.H * 2 if mode == 10 else 0)
      real_mode = 2 if mode == 10 else mode
      if mode == 10:
        # pos==0 prefill chunk of M tokens: store MTP KV for tokens 1..M-1 (M-1 items!) at pos 0..M-2
        self._emit_mtp_kv_only(M_kv, self.s["emb_ple"], self.s["mtp_h_save"], mode=2)
      else:
        self._emit_mtp_kv_only(M_kv, self.s["emb_ple"], self.s["mtp_h_save"], mode=real_mode)
    elif isinstance(key, tuple) and key[0] == "mtp_save_last":
      row_idx = key[1]
      self.ctx.launch(self.k_mtp_save_last, (64, 1, 1), (128, 1, 1), 0,
                      struct.pack("<QQi", self.s["mtp_h_save"], self.d_mtp_h_prev, row_idx))
    elif isinstance(key, tuple) and key[0] == "pf":
      _, M, do_df2, do_logits = key
      self._emit_forward(M, compute_logits=do_logits, write_recurrent=True,
                         capture_taps=do_df2, save_mtp_h=self.has_mtp)
      if do_df2:
        self._emit_df2_ctx_append(M, ind_m=False)
    else:
      raise ValueError(key)
    recs = self.ctx.pending
    self.ctx.pending = []
    va = self.ctx.graph_instantiate(recs)
    self.graphs[key] = va
    return va

  def _upload_emb_ple(self, sub: np.ndarray, commit_len: int):
    m = len(sub)
    self.host.prepare_step(0, sub, commit_len, self._h_ep[:m], self._h_ep[m:2*m])
    self.ctx.ace.h2d(self.s["emb_ple"], memoryview(self._h_ep[:2*m]).cast("B"))

  def prefill(self, token_ids: list[int]) -> int:
    self.reset_state()
    n = len(token_ids)
    assert n > 0
    arr = np.asarray(token_ids, dtype=np.int32)
    C = self.prefill_chunk
    df2_start = max(0, n - self.DF2_SWA)

    pos = 0
    while pos < n:
      rem = n - pos
      if rem >= C:
        m = C
      elif rem >= 128 and C > 128:
        m = 128
      elif rem >= 64 and C > 64:
        m = 64
      elif rem >= 16:
        m = 16
      else:
        m = 1
      is_last = (pos + m == n)
      do_df2 = self.has_df2 and (pos + m > df2_start)
      sub = arr[pos:pos + m]
      self._upload_emb_ple(sub, m)
      self._set_state(pos, df2_ctx_pos=pos, n_acc=m)

      if m == 1 and is_last:
        g = self._get_graph("m1")
      else:
        g = self._get_graph(("pf", m, do_df2, is_last))
      self.ctx.graph_launch(g)
      self.ctx.synchronize()

      if self.has_mtp:
        # Update MTP KV cache aligned with trunk hidden states!
        if pos == 0:
          if m > 1:
            self._set_state(0, 0, m - 1, 0)
            self.ctx.graph_launch(self._get_graph(("mtp_kv", m - 1, 10)))
            self.ctx.synchronize()
        else:
          self._set_state(pos - 1, 0, m, 0)
          self.ctx.graph_launch(self._get_graph(("mtp_kv", m, 1)))
          self.ctx.synchronize()
        # Save last row of mtp_h_save into d_mtp_h_prev (and for is_last, h_save[m-1] is used directly!)
        self.ctx.graph_launch(self._get_graph(("mtp_save_last", m - 1)))
        self.ctx.synchronize()

      pos += m
      if do_df2:
        self.df2_ctx_len = pos

    self.pos = n
    return int(self._read_out_ids(1)[0])

  def step_m1(self, tok_id: int) -> int:
    t_arr = np.array([tok_id], dtype=np.int32)
    self.host.prepare_step(0, t_arr, 1, self._h_ep[:1], self._h_ep[1:2])
    g = self._get_graph("m1")
    self._launch_chained_sync(
      [(self.s["emb_ple"], 2 * self.H * 2), (self.d_state, 16)],
      [memoryview(self._h_ep[:2]).cast("B"), struct.pack("<iiii", self.pos, self.pos, 1, 0)],
      g,
    )
    self.pos += 1
    if self.has_df2:
      self.df2_ctx_len = self.pos
    return int(self._read_out_ids(1)[0])

  def generate_base(self, prompt_ids: list[int], max_new: int = 128, stop_on_eos: bool = True):
    t0 = time.perf_counter()
    nxt = self.prefill(prompt_ids)
    t_pf = time.perf_counter() - t0
    out = [nxt]
    t1 = time.perf_counter()
    for _ in range(max_new - 1):
      if stop_on_eos and nxt in self.STOP_IDS: break
      nxt = self.step_m1(nxt)
      out.append(nxt)
    t_dec = time.perf_counter() - t1
    return out, t_pf, t_dec

  # ---- Built-in MTP Chained Speculative Generation (1-Repo, 100% Bit-Exact Lossless!) ----
  def _mtp_draft_chain(self, anchor: int, k_draft: int, mtp_pos0: int, h_idx: int, do_commit_gdn: bool, n_acc: int) -> np.ndarray:
    drafts = np.empty(k_draft, dtype=np.int32)
    cur_tok = anchor
    for d in range(k_draft):
      self._h_df2_tok1[0] = cur_tok
      self.host.decode_embed(self._h_df2_tok1, self._h_df2_emb[:1])
      if d == 0:
        g = self._get_graph("mtp_draft0_commit" if do_commit_gdn else "mtp_draft0")
      else:
        g = self._get_graph("mtp_draft_chain")
      self._launch_chained_sync(
        [(self.s["mtp_emb1"], self.H * 2), (self.d_state, 16)],
        [memoryview(self._h_df2_emb[:1]).cast("B"), struct.pack("<iiii", mtp_pos0 + d, 0, n_acc if d == 0 else 0, h_idx if d == 0 else 0)],
        g,
      )
      cur_tok = int(self._read_out_ids(1)[0])
      drafts[d] = cur_tok
    return drafts

  def generate_mtp(self, prompt_ids: list[int], max_new: int = 128, k_spec: int | None = None, stop_on_eos: bool = True):
    assert self.has_mtp
    K = self.mtp_k if k_spec is None else max(1, min(7, int(k_spec)))
    t0 = time.perf_counter()
    anchor = self.prefill(prompt_ids)
    t_pf = time.perf_counter() - t0
    out = [anchor]
    if stop_on_eos and anchor in self.STOP_IDS:
      return out, t_pf, 0.0, 0, 1.0

    t1 = time.perf_counter()
    # After prefill, d_mtp_h_prev holds h_trunk[n-1]; copy to mtp_h_save[0] (or h_idx=0 if prefill last chunk had m==1)!
    # Use d_mtp_h_prev directly via copy into mtp_h_save[0] (1 D2D 32 KB) so draft0 always reads mtp_h_save[h_idx]!
    gpu_backend.d2d_batch(self.ctx, [(self.s["mtp_h_save"], self.d_mtp_h_prev, self.HC_DIM * 4)])
    drafts = self._mtp_draft_chain(anchor, K, mtp_pos0=self.pos - 1, h_idx=0, do_commit_gdn=False, n_acc=0)
    rounds, acc_total = 0, 0

    g_ver = self._get_graph(("verify", K + 1))
    blk_toks = np.empty(K + 1, dtype=np.int32)

    while len(out) < max_new:
      blk_toks[0] = anchor
      blk_toks[1:] = drafts
      self.host.prepare_step(0, blk_toks, 0, self._h_ep[:K + 1], self._h_ep[K + 1 : 2 * (K + 1)])
      old_pos = self.pos
      self._launch_chained_sync(
        [(self.s["emb_ple"], 2 * (K + 1) * self.H * 2), (self.d_state, 16)],
        [memoryview(self._h_ep[:2 * (K + 1)]).cast("B"), struct.pack("<iiii", old_pos, old_pos, 0, 0)],
        g_ver,
      )
      ver_ids = self._read_out_ids(K + 1)
      n_acc = 1
      hit_eos = False
      for k in range(K):
        if ver_ids[k] == int(drafts[k]):
          n_acc += 1
          if stop_on_eos and ver_ids[k] in self.STOP_IDS:
            hit_eos = True
            break
        else:
          break

      bonus = int(ver_ids[n_acc - 1])
      self.host.commit_slot(0, blk_toks, n_acc)
      self.pos += n_acc
      rounds += 1
      acc_total += n_acc

      for k in range(n_acc - 1):
        out.append(int(drafts[k]))
      if not hit_eos and len(out) < max_new:
        out.append(bonus)
        if stop_on_eos and bonus in self.STOP_IDS:
          hit_eos = True

      if hit_eos or len(out) >= max_new:
        self._set_state(self.pos, old_pos, n_acc, n_acc - 1)
        self.ctx.graph_launch(self._get_graph("commit_only"))
        self.ctx.synchronize()
        break

      # Post-verify MTP KV catchup for accepted drafts (n_acc - 1 tokens at MTP pos old_pos .. old_pos + n_acc - 2)!
      if n_acc >= 2:
        self._set_state(old_pos, old_pos, n_acc - 1, 0)
        self.ctx.graph_launch(self._get_graph(("mtp_kv", n_acc - 1, 2)))
        self.ctx.synchronize()

      anchor = bonus
      drafts = self._mtp_draft_chain(anchor, K, mtp_pos0=self.pos - 1, h_idx=n_acc - 1, do_commit_gdn=True, n_acc=n_acc)

    t_dec = time.perf_counter() - t1
    return out[:max_new], t_pf, t_dec, rounds, acc_total / max(1, rounds)

  # ---- DFlash-2 Parallel Speculative Generation (with Optional Confidence-Adaptive Dynamic verify_M!) ----
  def _df2_draft_only(self, anchor_tok: int, commit_n_acc: int, commit_pos: int, tau: float = 0.0) -> tuple[np.ndarray, int]:
    self._h_df2_tok1[0] = anchor_tok
    self.host.decode_embed(self._h_df2_tok1, self._h_df2_emb[:1])
    g = self._get_graph("commit_draft")
    raw = self._launch_chained_d2h(
      [(self.s["df2_emb"], self.H * 2), (self.d_state, 16)],
      [memoryview(self._h_df2_emb[:1]).cast("B"), struct.pack("<iiii", self.pos, commit_pos, commit_n_acc, 0)],
      g, self.s["df2_pack"], 7 * 16 * 8 + 7 * 256 * 2,
    )
    top_v = np.frombuffer(raw, dtype=np.float32, count=7 * 16, offset=0)
    top_i = np.frombuffer(raw, dtype=np.int32,   count=7 * 16, offset=7 * 16 * 4)
    gate  = np.frombuffer(raw, dtype=np.uint16,  count=7 * 256, offset=7 * 16 * 8)
    self.host.df2_select(top_v, top_i, gate, anchor_tok, 7, self._h_draft_out)
    k_use = 7
    if tau > 0.0:
      # Compute cumulative / per-step top-1 softmax probability over top-16 logits
      v2 = top_v.reshape(7, 16)
      k_use = 1
      for e in range(7):
        row = v2[e]
        ex = np.exp(row - row[0])
        p0 = float(1.0 / ex.sum())
        if e == 0:
          continue
        if p0 >= tau:
          k_use = e + 1
        else:
          break
    return self._h_draft_out[:k_use].copy(), k_use

  def generate_dflash2(self, prompt_ids: list[int], max_new: int = 128, tau: float | None = None, stop_on_eos: bool = True):
    assert self.has_df2
    use_tau = self.dyn_tau if tau is None else float(tau)
    t0 = time.perf_counter()
    anchor = self.prefill(prompt_ids)
    t_pf = time.perf_counter() - t0
    out = [anchor]
    if stop_on_eos and anchor in self.STOP_IDS:
      return out, t_pf, 0.0, 0, 0.0

    t1 = time.perf_counter()
    drafts, k_use = self._df2_draft_only(anchor, commit_n_acc=0, commit_pos=self.pos, tau=use_tau)
    rounds, acc_total = 0, 0
    blk_toks = np.empty(8, dtype=np.int32)

    while len(out) < max_new:
      M_v = 1 + k_use
      g_ver = self._get_graph("verify8" if M_v == 8 else ("verify", M_v))
      blk_toks[0] = anchor
      blk_toks[1:M_v] = drafts
      self.host.prepare_step(0, blk_toks[:M_v], 0, self._h_ep[:M_v], self._h_ep[M_v : 2 * M_v])
      old_pos = self.pos
      self._launch_chained_sync(
        [(self.s["emb_ple"], 2 * M_v * self.H * 2), (self.d_state, 16)],
        [memoryview(self._h_ep[:2 * M_v]).cast("B"), struct.pack("<iiii", old_pos, old_pos, 0, 0)],
        g_ver,
      )

      ver_ids = self._read_out_ids(M_v)
      n_acc = 1
      hit_eos = False
      for k in range(k_use):
        if ver_ids[k] == int(drafts[k]):
          n_acc += 1
          if stop_on_eos and ver_ids[k] in self.STOP_IDS:
            hit_eos = True
            break
        else:
          break

      bonus = int(ver_ids[n_acc - 1])
      self.host.commit_slot(0, blk_toks[:M_v], n_acc)
      self.pos += n_acc
      self.df2_ctx_len = self.pos
      rounds += 1
      acc_total += n_acc

      for k in range(n_acc - 1):
        out.append(int(drafts[k]))
      if not hit_eos and len(out) < max_new:
        out.append(bonus)
        if stop_on_eos and bonus in self.STOP_IDS:
          hit_eos = True

      if hit_eos or len(out) >= max_new:
        self._set_state(self.pos, df2_ctx_pos=old_pos, n_acc=n_acc)
        self.ctx.graph_launch(self._get_graph("commit_draft"))
        self.ctx.synchronize()
        break

      anchor = bonus
      drafts, k_use = self._df2_draft_only(anchor, commit_n_acc=n_acc, commit_pos=old_pos, tau=use_tau)

    t_dec = time.perf_counter() - t1
    mean_acc = acc_total / max(1, rounds)
    return out[:max_new], t_pf, t_dec, rounds, mean_acc


def format_chat(tok, user_msg: str, enable_thinking: bool = False) -> list[int]:
  if enable_thinking:
    prompt = f"<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>"
  else:
    prompt = f"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think></think>"
  return tok.encode(prompt, add_special_tokens=False).ids


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
  ap.add_argument("--draft-dir", type=Path, default=DFLASH_DIR)
  ap.add_argument("--spec", default="mtp", choices=["mtp", "dflash2", "none"])
  ap.add_argument("--mtp-k", type=int, default=3)
  ap.add_argument("--tau", type=float, default=0.0)
  ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "usb"])
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--kv-mode", default="q4", choices=["q4", "k3v2"])
  ap.add_argument("--max-ctx", type=int, default=262144)
  ap.add_argument("--ngram-mb", type=int, default=2048)
  ap.add_argument("--prefill-chunk", type=int, default=256)
  ap.add_argument("--test-lossless", action="store_true")
  ap.add_argument("--bench", action="store_true")
  ap.add_argument("--niah-200k", action="store_true")
  ap.add_argument("--prompt", default="Write a Python function to compute the 20th Fibonacci number and explain its time complexity in 3 sentences.")
  ap.add_argument("--max-new", type=int, default=256)
  args = ap.parse_args()

  r = AgentVenusRunner(
    model_dir=args.model_dir,
    dflash_dir=args.draft_dir if args.spec == "dflash2" else None,
    spec_mode=args.spec,
    mtp_k=args.mtp_k,
    dyn_tau=args.tau,
    kv_mode=args.kv_mode,
    max_ctx=args.max_ctx,
    ngram_cache_mb=args.ngram_mb,
    prefill_chunk=args.prefill_chunk,
    backend=args.backend,
    device_id=args.device,
  )

  pids = format_chat(r.tok, args.prompt, enable_thinking=False)
  out_base, t_pf, t_dec = r.generate_base(pids, max_new=args.max_new)
  print(f"\n=== BASE M=1 ({len(pids)} prompt -> {len(out_base)} gen) ===")
  print(f"Prefill: {len(pids)/t_pf:.1f} tok/s ({t_pf*1000:.1f} ms) | Decode: {(len(out_base)-1)/max(t_dec,1e-6):.1f} tok/s ({t_dec*1000:.1f} ms)", flush=True)

  if args.test_lossless and r.spec_mode != "none":
    if r.spec_mode == "mtp":
      out_s, t_pf2, t_dec2, rnds, macc = r.generate_mtp(pids, max_new=args.max_new)
      out_s2, _, t_dec3, rnds3, macc3 = r.generate_mtp(pids, max_new=args.max_new)
    else:
      out_s, t_pf2, t_dec2, rnds, macc = r.generate_dflash2(pids, max_new=args.max_new)
      out_s2, _, t_dec3, rnds3, macc3 = r.generate_dflash2(pids, max_new=args.max_new)
    match = sum(1 for a, b in zip(out_base, out_s) if a == b)
    print(f"=== {r.spec_mode.upper()} LOSSLESS CHECK ({match}/{len(out_base)} EXACT MATCH) ===")
    print(f"Cold: {(len(out_s)-1)/max(t_dec2,1e-6):.1f} tok/s (AL={macc:.2f}, {rnds} rnds) | "
          f"Warm: {(len(out_s2)-1)/max(t_dec3,1e-6):.1f} tok/s (AL={macc3:.2f}, match={out_s2==out_base})", flush=True)
    if match != len(out_base):
      for i, (a, b) in enumerate(zip(out_base, out_s)):
        if a != b:
          print(f"  FIRST DIFF at idx {i}: base={a} ({r.tok.decode([a])!r}) vs spec={b} ({r.tok.decode([b])!r})")
          break

  if args.bench:
    workloads = [
      ("Math",  "Solve step by step: Find all positive integers n such that n^2 + 3n + 5 is divisible by 121, and prove your answer.", True),
      ("Code",  "Write a complete, well-commented C++17 lock-free single-producer single-consumer ring buffer class with push, pop, and memory orderings.", False),
      ("Mixed", "Explain how B-trees work in databases and write a clean Python BTreeNode search + split implementation with complexity analysis.", False),
      ("Prose", "Explain in detail how modern GPUs hide memory latency using warps, tensor cores, and shared memory tiling.", False),
    ]
    print(f"\n=== DECODE BENCHMARKS ({r.spec_mode.upper()}, k={r.mtp_k if r.has_mtp else 7}, tau={r.dyn_tau}, Warm, 256 tokens) ===")
    tps_list = []
    for name, pr, th in workloads:
      w_ids = format_chat(r.tok, pr, enable_thinking=th)
      fn = r.generate_mtp if r.has_mtp else r.generate_dflash2
      fn(w_ids, max_new=256)
      o, tpf, tdc, rn, ma = fn(w_ids, max_new=256)
      tps = (len(o) - 1) / max(tdc, 1e-6)
      tps_list.append(tps)
      print(f"  {name:6s}: {tps:6.1f} tok/s | mean_acc={ma:.2f} | {tdc*1000/max(1,rn):.2f} ms/rnd | {len(o)} toks in {tdc*1000:.0f} ms ({rn} rnds)", flush=True)
    print(f"  4-DOMAIN AVG: {sum(tps_list)/len(tps_list):.1f} tok/s", flush=True)

    print(f"\n=== COLD PREFILL BENCHMARKS (UNIQUE FILLER, chunk={r.prefill_chunk}) ===")
    for plen in (4096, 16384, 32768):
      lines = [f"Record {i:06d}: sensor node alpha-{i%97:02d} logged telemetry value {((i*7919+13)%100000):05d} at sector {i%53}.\n"
               for i in range(plen // 16 + 64)]
      p_ids = r.tok.encode("".join(lines), add_special_tokens=False).ids[:plen]
      t0 = time.perf_counter()
      r.prefill(p_ids)
      dt = time.perf_counter() - t0
      print(f"  Prefill {len(p_ids):6d} toks: {len(p_ids)/dt:7.1f} tok/s ({dt:.2f}s)", flush=True)

  if args.niah_200k:
    print("\n=== 208K UNIQUE-FILLER NEEDLE-IN-A-HAYSTACK ===")
    q_head = r.tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nRead the entire log carefully and remember every detail.\n\n", add_special_tokens=False).ids
    needle = r.tok.encode("\nIMPORTANT SECRET FACT: The secret vault override passcode for Project Aurora is EMERALD-FALCON-9472.\n", add_special_tokens=False).ids
    q_tail = r.tok.encode("\n\nBased solely on the log above, what is the exact secret vault override passcode for Project Aurora? Reply with only the passcode.<|im_end|>\n<|im_start|>assistant\n<think></think>", add_special_tokens=False).ids
    lines_a = [f"Log entry {i:06d}: facility monitor sector-{i%89:02d} reported pressure {(i*104729)%99991:05d} Pa and flux {(i*3571)%8999:04d} on channel {i%31}.\n"
               for i in range(3200)]
    lines_b = [f"Log entry {i+3200:06d}: facility monitor sector-{(i+3200)%89:02d} reported pressure {((i+3200)*104729)%99991:05d} Pa and flux {((i+3200)*3571)%8999:04d} on channel {(i+3200)%31}.\n"
               for i in range(3200)]
    hay_a = r.tok.encode("".join(lines_a), add_special_tokens=False).ids
    hay_b = r.tok.encode("".join(lines_b), add_special_tokens=False).ids
    target = 208000
    half = (target - len(q_head) - len(needle) - len(q_tail)) // 2
    prompt_208k = q_head + hay_a[:half] + needle + hay_b[:half] + q_tail
    print(f"  Prefilling {len(prompt_208k):,} unique-filler tokens (needle at ~{half:,})...", flush=True)
    if r.has_mtp:
      o, t_pf, t_dc, rn, ma = r.generate_mtp(prompt_208k, max_new=32)
    elif r.has_df2:
      o, t_pf, t_dc, rn, ma = r.generate_dflash2(prompt_208k, max_new=32)
    else:
      o, t_pf, t_dc = r.generate_base(prompt_208k, max_new=32); rn, ma = 0, 1.0
    ans = r.tok.decode(o)
    passed = "EMERALD-FALCON-9472" in ans
    print(f"  208K Prefill: {len(prompt_208k)/t_pf:.1f} tok/s ({t_pf:.1f}s) | Decode@208K: {(len(o)-1)/max(t_dc,1e-6):.1f} tok/s (mean_acc={ma:.2f})")
    print(f"  Answer: {ans!r} -> {'PASS!' if passed else 'FAIL'}", flush=True)

  r.host.close()
  if r.st_df2: r.st_df2.close()


if __name__ == "__main__":
  main()
