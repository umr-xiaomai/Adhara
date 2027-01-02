"""Optional CUDA acceleration backends (Triton Grouped GEMM, torch._grouped_mm, FLA DeltaNet).

All third-party GPU libraries (``triton``, ``fla``) are imported lazily on CUDA only.
Every primitive provides an exact PyTorch fallback on CPU, NPU, deterministic mode,
or environments without Triton/FLA installed.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
import torch.nn.functional as F

KERNEL_BACKENDS = ("auto", "pytorch", "triton", "grouped_mm")

_TRITON_CACHE: tuple[bool, Any, Any] | None = None
_FLA_CACHE: tuple[bool, Any, dict[str, bool]] | None = None
_FLA_DTYPE_CACHE: dict[tuple[int, torch.dtype], tuple[torch.dtype, torch.dtype]] = {}
_GROUPED_MM_PROBED: dict[tuple[int, torch.dtype], bool] = {}


def _load_triton() -> tuple[bool, Any, Any]:
    global _TRITON_CACHE
    if _TRITON_CACHE is not None:
        return _TRITON_CACHE
    try:
        import triton  # type: ignore[import-not-found]
        import triton.language as tl  # type: ignore[import-not-found]

        _TRITON_CACHE = (True, triton, tl)
    except Exception:
        _TRITON_CACHE = (False, None, None)
    return _TRITON_CACHE


def _load_fla() -> tuple[bool, Any, dict[str, bool]]:
    global _FLA_CACHE
    if _FLA_CACHE is not None:
        return _FLA_CACHE
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore[import-not-found]

        params = set(inspect.signature(chunk_gated_delta_rule).parameters.keys())
        meta = {
            "has_head_first": "head_first" in params,
            "has_cu_seqlens": "cu_seqlens" in params,
            "has_scale": "scale" in params,
        }
        _FLA_CACHE = (True, chunk_gated_delta_rule, meta)
    except Exception:
        _FLA_CACHE = (False, None, {})
    return _FLA_CACHE


def has_triton_cuda() -> bool:
    return bool(torch.cuda.is_available() and _load_triton()[0])


def has_fla_cuda() -> bool:
    return bool(torch.cuda.is_available() and _load_fla()[0])


def has_native_grouped_mm(device: torch.device, dtype: torch.dtype) -> bool:
    """Probe whether PyTorch native CUTLASS/cuBLAS ``torch._grouped_mm`` works on this GPU/dtype."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return False
    if not hasattr(torch, "_grouped_mm"):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(idx), dtype)
    cached = _GROUPED_MM_PROBED.get(key)
    if cached is not None:
        return cached
    try:
        a = torch.zeros((32, 32), device=device, dtype=dtype)
        b = torch.zeros((2, 32, 32), device=device, dtype=dtype)
        offs = torch.tensor([16, 32], device=device, dtype=torch.int32)
        _ = torch._grouped_mm(a, b, offs=offs)
        # Also probe 2D x 2D backward dW form (dy.T @ x) so backward never fails unexpectedly.
        dy = torch.zeros((32, 32), device=device, dtype=dtype)
        _ = torch._grouped_mm(dy.transpose(0, 1), a, offs=offs)
        _GROUPED_MM_PROBED[key] = True
    except Exception:
        _GROUPED_MM_PROBED[key] = False
    return _GROUPED_MM_PROBED[key]


def backend_capabilities(device: torch.device | None = None) -> dict[str, Any]:
    """Report which accelerated CUDA backends are usable on the current host."""
    dev = device if device is not None else (torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu"))
    return {
        "device": str(dev),
        "triton": bool(dev.type == "cuda" and _load_triton()[0]),
        "fla_gated_delta": bool(dev.type == "cuda" and _load_fla()[0]),
        "native_grouped_mm_bf16": has_native_grouped_mm(dev, torch.bfloat16),
        "native_grouped_mm_fp16": has_native_grouped_mm(dev, torch.float16),
    }


# ---------------------------------------------------------------------------
# Triton Zero-Sync Grouped GEMM (supports multi-page base_slot offsets!)
# ---------------------------------------------------------------------------

_TRITON_KERNELS: tuple[Any, ...] | None = None


def _get_triton_grouped_kernels() -> tuple[Any, ...] | None:
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    ok, triton, tl = _load_triton()
    if not ok:
        return None

    @triton.jit
    def _grouped_mm_ab_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        offs_ptr,
        base_slot,
        N: tl.constexpr,
        K: tl.constexpr,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        e = tl.program_id(0)
        pid_n = tl.program_id(1)
        g_idx = base_slot + e
        start_m = tl.load(offs_ptr + g_idx).to(tl.int32)
        end_m = tl.load(offs_ptr + g_idx + 1).to(tl.int32)
        m_len = end_m - start_m
        if m_len <= 0:
            return

        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_n = offs_n < N
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        b_base = b_ptr + e.to(tl.int64) * stride_be

        m0 = 0
        while m0 < m_len:
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < m_len
            row_ids = (start_m + offs_m).to(tl.int64)

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            k0 = 0
            while k0 < K:
                cur_k = k0 + offs_k
                mask_k = cur_k < K
                a_ptrs = a_ptr + row_ids[:, None] * stride_am + cur_k[None, :] * stride_ak
                b_ptrs = b_base + cur_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
                a_tile = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b_tile = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                acc += tl.dot(a_tile, b_tile)
                k0 += BLOCK_K

            c_ptrs = c_ptr + row_ids[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])
            m0 += BLOCK_M

    @triton.jit
    def _grouped_mm_atb_kernel(
        dy_ptr,
        x_ptr,
        dw_ptr,
        offs_ptr,
        base_slot,
        N: tl.constexpr,
        K: tl.constexpr,
        stride_dym,
        stride_dyn,
        stride_xm,
        stride_xk,
        stride_dwe,
        stride_dwn,
        stride_dwk,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        g_idx = base_slot + e
        start_m = tl.load(offs_ptr + g_idx).to(tl.int32)
        end_m = tl.load(offs_ptr + g_idx + 1).to(tl.int32)
        m_len = end_m - start_m
        if m_len <= 0:
            return

        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask_n = offs_n < N
        mask_k = offs_k < K

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        m0 = 0
        while m0 < m_len:
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < m_len
            row_ids = (start_m + offs_m).to(tl.int64)
            dy_ptrs = dy_ptr + row_ids[:, None] * stride_dym + offs_n[None, :] * stride_dyn
            x_ptrs = x_ptr + row_ids[:, None] * stride_xm + offs_k[None, :] * stride_xk
            dy_tile = tl.load(dy_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            acc += tl.dot(tl.trans(dy_tile), x_tile)
            m0 += BLOCK_M

        dw_ptrs = dw_ptr + e.to(tl.int64) * stride_dwe + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk
        tl.store(dw_ptrs, acc.to(dw_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_k[None, :])

    @triton.jit
    def _grouped_gather_ab_kernel(
        a_ptr,
        tokens_ptr,
        b_ptr,
        c_ptr,
        offs_ptr,
        base_slot,
        N: tl.constexpr,
        K: tl.constexpr,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Gather-in-kernel grouped GEMM: C[m] = A[tokens[m]] @ B[e]. Eliminates x_sorted HBM copy."""
        e = tl.program_id(0)
        pid_n = tl.program_id(1)
        g_idx = base_slot + e
        start_m = tl.load(offs_ptr + g_idx).to(tl.int32)
        end_m = tl.load(offs_ptr + g_idx + 1).to(tl.int32)
        m_len = end_m - start_m
        if m_len <= 0:
            return

        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_n = offs_n < N
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        b_base = b_ptr + e.to(tl.int64) * stride_be

        m0 = 0
        while m0 < m_len:
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < m_len
            row_ids = (start_m + offs_m).to(tl.int64)
            tok_ids = tl.load(tokens_ptr + row_ids, mask=mask_m, other=0).to(tl.int64)

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            k0 = 0
            while k0 < K:
                cur_k = k0 + offs_k
                mask_k = cur_k < K
                a_ptrs = a_ptr + tok_ids[:, None] * stride_am + cur_k[None, :] * stride_ak
                b_ptrs = b_base + cur_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
                a_tile = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b_tile = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                acc += tl.dot(a_tile, b_tile)
                k0 += BLOCK_K

            c_ptrs = c_ptr + row_ids[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])
            m0 += BLOCK_M

    @triton.jit
    def _grouped_ab_scatter_add_kernel(
        a_ptr,
        tokens_ptr,
        b_ptr,
        c_ptr,
        offs_ptr,
        base_slot,
        N: tl.constexpr,
        K: tl.constexpr,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Scatter-add-in-kernel grouped GEMM: C_fp32[tokens[m]] += A[m] @ B[e]. Eliminates values buffer."""
        e = tl.program_id(0)
        pid_n = tl.program_id(1)
        g_idx = base_slot + e
        start_m = tl.load(offs_ptr + g_idx).to(tl.int32)
        end_m = tl.load(offs_ptr + g_idx + 1).to(tl.int32)
        m_len = end_m - start_m
        if m_len <= 0:
            return

        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_n = offs_n < N
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        b_base = b_ptr + e.to(tl.int64) * stride_be

        m0 = 0
        while m0 < m_len:
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < m_len
            row_ids = (start_m + offs_m).to(tl.int64)
            tok_ids = tl.load(tokens_ptr + row_ids, mask=mask_m, other=0).to(tl.int64)

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            k0 = 0
            while k0 < K:
                cur_k = k0 + offs_k
                mask_k = cur_k < K
                a_ptrs = a_ptr + row_ids[:, None] * stride_am + cur_k[None, :] * stride_ak
                b_ptrs = b_base + cur_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
                a_tile = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b_tile = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                acc += tl.dot(a_tile, b_tile)
                k0 += BLOCK_K

            c_ptrs = c_ptr + tok_ids[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.atomic_add(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])
            m0 += BLOCK_M

    @triton.jit
    def _grouped_atb_gather_kernel(
        dy_ptr,
        x_ptr,
        tokens_ptr,
        dw_ptr,
        offs_ptr,
        base_slot,
        N: tl.constexpr,
        K: tl.constexpr,
        stride_dym,
        stride_dyn,
        stride_xm,
        stride_xk,
        stride_dwe,
        stride_dwn,
        stride_dwk,
        GATHER_DY: tl.constexpr,
        GATHER_X: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped dW = dY^T @ X with optional L2-resident token gather on dY or X."""
        e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        g_idx = base_slot + e
        start_m = tl.load(offs_ptr + g_idx).to(tl.int32)
        end_m = tl.load(offs_ptr + g_idx + 1).to(tl.int32)
        m_len = end_m - start_m
        if m_len <= 0:
            return

        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask_n = offs_n < N
        mask_k = offs_k < K

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        m0 = 0
        while m0 < m_len:
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < m_len
            row_ids = (start_m + offs_m).to(tl.int64)
            tok_ids = tl.load(tokens_ptr + row_ids, mask=mask_m, other=0).to(tl.int64)
            dy_rows = tok_ids if GATHER_DY else row_ids
            x_rows = tok_ids if GATHER_X else row_ids
            dy_ptrs = dy_ptr + dy_rows[:, None] * stride_dym + offs_n[None, :] * stride_dyn
            x_ptrs = x_ptr + x_rows[:, None] * stride_xm + offs_k[None, :] * stride_xk
            dy_tile = tl.load(dy_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            acc += tl.dot(tl.trans(dy_tile), x_tile)
            m0 += BLOCK_M

        dw_ptrs = dw_ptr + e.to(tl.int64) * stride_dwe + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk
        tl.store(dw_ptrs, acc.to(dw_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_k[None, :])

    @triton.jit
    def _fused_norm_swiglu_gate_fwd_kernel(
        ug_ptr,
        g_ptr,
        h_ptr,
        M,
        R: tl.constexpr,
        stride_ug_m,
        stride_h_m,
        eps,
        BLOCK_M: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused SwiGLU + L2-Normalize + scalar routing gate in FP32 registers."""
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_r = tl.arange(0, BLOCK_R)
        mask_m = offs_m < M
        mask_r = offs_r < R
        mask_mr = mask_m[:, None] & mask_r[None, :]

        m64 = offs_m.to(tl.int64)
        r64 = offs_r.to(tl.int64)
        a1 = tl.load(ug_ptr + m64[:, None] * stride_ug_m + r64[None, :], mask=mask_mr, other=0.0).to(tl.float32)
        a2 = tl.load(ug_ptr + m64[:, None] * stride_ug_m + (R + r64[None, :]), mask=mask_mr, other=0.0).to(tl.float32)
        gate = tl.load(g_ptr + m64, mask=mask_m, other=0.0).to(tl.float32)

        sig = tl.sigmoid(a2)
        z = tl.where(mask_r[None, :], (a2 * sig) * a1, 0.0)
        norm = tl.sqrt(tl.sum(z * z, axis=1))
        denom = tl.maximum(norm, eps)
        h = (z / denom[:, None]) * gate[:, None]
        tl.store(h_ptr + m64[:, None] * stride_h_m + r64[None, :], h.to(h_ptr.dtype.element_ty), mask=mask_mr)

    @triton.jit
    def _fused_norm_swiglu_gate_bwd_kernel(
        ug_ptr,
        g_ptr,
        dh_ptr,
        dug_ptr,
        dg_ptr,
        M,
        R: tl.constexpr,
        stride_ug_m,
        stride_dh_m,
        stride_dug_m,
        eps,
        BLOCK_M: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Exact analytic backward for fused SwiGLU + L2-Normalize + scalar routing gate."""
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_r = tl.arange(0, BLOCK_R)
        mask_m = offs_m < M
        mask_r = offs_r < R
        mask_mr = mask_m[:, None] & mask_r[None, :]

        m64 = offs_m.to(tl.int64)
        r64 = offs_r.to(tl.int64)
        a1 = tl.load(ug_ptr + m64[:, None] * stride_ug_m + r64[None, :], mask=mask_mr, other=0.0).to(tl.float32)
        a2 = tl.load(ug_ptr + m64[:, None] * stride_ug_m + (R + r64[None, :]), mask=mask_mr, other=0.0).to(tl.float32)
        gate = tl.load(g_ptr + m64, mask=mask_m, other=0.0).to(tl.float32)
        dh = tl.load(dh_ptr + m64[:, None] * stride_dh_m + r64[None, :], mask=mask_mr, other=0.0).to(tl.float32)

        sig = tl.sigmoid(a2)
        s = a2 * sig
        z = tl.where(mask_r[None, :], s * a1, 0.0)
        norm = tl.sqrt(tl.sum(z * z, axis=1))
        denom = tl.maximum(norm, eps)
        z_hat = z / denom[:, None]

        dg = tl.sum(tl.where(mask_r[None, :], dh * z_hat, 0.0), axis=1)
        tl.store(dg_ptr + m64, dg.to(dg_ptr.dtype.element_ty), mask=mask_m)

        dz_hat = dh * gate[:, None]
        dot = tl.sum(tl.where(mask_r[None, :], z_hat * dz_hat, 0.0), axis=1)
        dz_normed = (dz_hat - z_hat * dot[:, None]) / denom[:, None]
        dz_clamped = dz_hat / eps
        dz = tl.where((norm > eps)[:, None], dz_normed, dz_clamped)

        da1 = dz * s
        da2 = dz * a1 * sig * (1.0 + a2 * (1.0 - sig))
        tl.store(dug_ptr + m64[:, None] * stride_dug_m + r64[None, :], da1.to(dug_ptr.dtype.element_ty), mask=mask_mr)
        tl.store(
            dug_ptr + m64[:, None] * stride_dug_m + (R + r64[None, :]),
            da2.to(dug_ptr.dtype.element_ty),
            mask=mask_mr,
        )

    _TRITON_KERNELS = (
        _grouped_mm_ab_kernel,
        _grouped_mm_atb_kernel,
        _grouped_gather_ab_kernel,
        _grouped_ab_scatter_add_kernel,
        _grouped_atb_gather_kernel,
        _fused_norm_swiglu_gate_fwd_kernel,
        _fused_norm_swiglu_gate_bwd_kernel,
    )
    return _TRITON_KERNELS


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _choose_block_sizes(n_dim: int, k_dim: int, dtype: torch.dtype) -> tuple[int, int, int, int, int]:
    is_lowp = dtype in (torch.bfloat16, torch.float16)
    block_m = 64 if is_lowp else 32
    if is_lowp and n_dim >= 128:
        block_n = 128
    elif n_dim >= 64:
        block_n = 64
    elif n_dim >= 32:
        block_n = 32
    else:
        block_n = 16
    block_k = 64 if k_dim >= 64 else (32 if k_dim >= 32 else 16)
    num_stages = 3 if is_lowp else 2
    num_warps = 8 if (is_lowp and block_n >= 128) else 4
    return block_m, block_n, block_k, num_stages, num_warps


def _triton_ab_launch(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    offs: torch.Tensor,
    base_slot: int,
) -> None:
    kernels = _get_triton_grouped_kernels()
    assert kernels is not None
    ab_kernel = kernels[0]
    e_cnt, k_dim, n_dim = b.shape
    block_m, block_n, block_k, num_stages, num_warps = _choose_block_sizes(n_dim, k_dim, a.dtype)
    grid = (e_cnt, _cdiv(n_dim, block_n))
    ab_kernel[grid](
        a,
        b,
        out,
        offs,
        base_slot,
        N=n_dim,
        K=k_dim,
        stride_am=a.stride(0),
        stride_ak=a.stride(1),
        stride_be=b.stride(0),
        stride_bk=b.stride(1),
        stride_bn=b.stride(2),
        stride_cm=out.stride(0),
        stride_cn=out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _triton_atb_launch(
    dy: torch.Tensor,
    x: torch.Tensor,
    dw: torch.Tensor,
    offs: torch.Tensor,
    base_slot: int,
) -> None:
    kernels = _get_triton_grouped_kernels()
    assert kernels is not None
    atb_kernel = kernels[1]
    e_cnt, n_dim, k_dim = dw.shape
    block_m, block_n, block_k, num_stages, num_warps = _choose_block_sizes(n_dim, k_dim, x.dtype)
    grid = (e_cnt, _cdiv(n_dim, block_n), _cdiv(k_dim, block_k))
    atb_kernel[grid](
        dy,
        x,
        dw,
        offs,
        base_slot,
        N=n_dim,
        K=k_dim,
        stride_dym=dy.stride(0),
        stride_dyn=dy.stride(1),
        stride_xm=x.stride(0),
        stride_xk=x.stride(1),
        stride_dwe=dw.stride(0),
        stride_dwn=dw.stride(1),
        stride_dwk=dw.stride(2),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _triton_gather_ab_launch(
    a_tok: torch.Tensor,
    tokens: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    offs: torch.Tensor,
    base_slot: int,
) -> None:
    kernels = _get_triton_grouped_kernels()
    assert kernels is not None
    gather_ab_kernel = kernels[2]
    e_cnt, k_dim, n_dim = b.shape
    block_m, block_n, block_k, num_stages, num_warps = _choose_block_sizes(n_dim, k_dim, a_tok.dtype)
    grid = (e_cnt, _cdiv(n_dim, block_n))
    gather_ab_kernel[grid](
        a_tok,
        tokens,
        b,
        out,
        offs,
        base_slot,
        N=n_dim,
        K=k_dim,
        stride_am=a_tok.stride(0),
        stride_ak=a_tok.stride(1),
        stride_be=b.stride(0),
        stride_bk=b.stride(1),
        stride_bn=b.stride(2),
        stride_cm=out.stride(0),
        stride_cn=out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _triton_ab_scatter_add_launch(
    a: torch.Tensor,
    tokens: torch.Tensor,
    b: torch.Tensor,
    out_fp32: torch.Tensor,
    offs: torch.Tensor,
    base_slot: int,
) -> None:
    kernels = _get_triton_grouped_kernels()
    assert kernels is not None
    scatter_ab_kernel = kernels[3]
    e_cnt, k_dim, n_dim = b.shape
    block_m, block_n, block_k, num_stages, num_warps = _choose_block_sizes(n_dim, k_dim, a.dtype)
    grid = (e_cnt, _cdiv(n_dim, block_n))
    scatter_ab_kernel[grid](
        a,
        tokens,
        b,
        out_fp32,
        offs,
        base_slot,
        N=n_dim,
        K=k_dim,
        stride_am=a.stride(0),
        stride_ak=a.stride(1),
        stride_be=b.stride(0),
        stride_bk=b.stride(1),
        stride_bn=b.stride(2),
        stride_cm=out_fp32.stride(0),
        stride_cn=out_fp32.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _triton_atb_gather_launch(
    dy: torch.Tensor,
    x: torch.Tensor,
    tokens: torch.Tensor,
    dw: torch.Tensor,
    offs: torch.Tensor,
    base_slot: int,
    *,
    gather_dy: bool,
    gather_x: bool,
) -> None:
    kernels = _get_triton_grouped_kernels()
    assert kernels is not None
    atb_gather_kernel = kernels[4]
    e_cnt, n_dim, k_dim = dw.shape
    block_m, block_n, block_k, num_stages, num_warps = _choose_block_sizes(n_dim, k_dim, x.dtype)
    grid = (e_cnt, _cdiv(n_dim, block_n), _cdiv(k_dim, block_k))
    atb_gather_kernel[grid](
        dy,
        x,
        tokens,
        dw,
        offs,
        base_slot,
        N=n_dim,
        K=k_dim,
        stride_dym=dy.stride(0),
        stride_dyn=dy.stride(1),
        stride_xm=x.stride(0),
        stride_xk=x.stride(1),
        stride_dwe=dw.stride(0),
        stride_dwn=dw.stride(1),
        stride_dwk=dw.stride(2),
        GATHER_DY=gather_dy,
        GATHER_X=gather_x,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


class _TritonMultiPageGroupedLinear(torch.autograd.Function):
    """Zero-copy multi-page grouped linear: Y[slice_e] = X[slice_e] @ W_page[e]^T."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, offs: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        offs_z = F.pad(offs.to(dtype=torch.int32).contiguous(), (1, 0), value=0)
        n_dim = weights[0].shape[1]
        out = torch.empty((x_c.shape[0], n_dim), device=x_c.device, dtype=x_c.dtype)
        w_cast = tuple(w if w.dtype == x_c.dtype else w.to(x_c.dtype) for w in weights)
        base = 0
        for w in w_cast:
            _triton_ab_launch(x_c, w.transpose(1, 2), out, offs_z, base)
            base += int(w.shape[0])
        ctx.save_for_backward(x_c, offs_z, *w_cast)
        ctx.orig_dtypes = tuple(w.dtype for w in weights)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        x_c, offs_z = saved[0], saved[1]
        w_cast = saved[2:]
        dy_c = grad_out.contiguous().to(x_c.dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x_c)
            base = 0
            for w in w_cast:
                _triton_ab_launch(dy_c, w, dx, offs_z, base)
                base += int(w.shape[0])

        dws: list[torch.Tensor | None] = []
        base = 0
        for i, (w, orig_dt) in enumerate(zip(w_cast, ctx.orig_dtypes)):
            if ctx.needs_input_grad[2 + i]:
                dw = torch.zeros_like(w)
                _triton_atb_launch(dy_c, x_c, dw, offs_z, base)
                dws.append(dw.to(orig_dt) if dw.dtype != orig_dt else dw)
            else:
                dws.append(None)
            base += int(w.shape[0])
        return (dx, None, *dws)


class _TritonGroupedGatherLinear(torch.autograd.Function):
    """Gather-in-kernel grouped linear: Y[m] = X_tok[tokens[m]] @ W[e]^T (zero x_sorted buffer)."""

    @staticmethod
    def forward(ctx, x_tok: torch.Tensor, tokens: torch.Tensor, offs: torch.Tensor, w_all: torch.Tensor) -> torch.Tensor:
        x_c = x_tok.contiguous()
        tok_i32 = tokens.to(dtype=torch.int32).contiguous()
        offs_z = F.pad(offs.to(dtype=torch.int32).contiguous(), (1, 0), value=0)
        w_c = w_all if w_all.dtype == x_c.dtype else w_all.to(x_c.dtype)
        out = torch.empty((tok_i32.shape[0], w_c.shape[1]), device=x_c.device, dtype=x_c.dtype)
        _triton_gather_ab_launch(x_c, tok_i32, w_c.transpose(1, 2), out, offs_z, 0)
        ctx.save_for_backward(x_c, tok_i32, offs_z, w_c)
        ctx.orig_w_dtype = w_all.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, tok_i32, offs_z, w_c = ctx.saved_tensors
        dy_c = grad_out.contiguous().to(x_c.dtype)
        dx = None
        if ctx.needs_input_grad[0]:
            dx_acc = torch.zeros((x_c.shape[0], x_c.shape[1]), device=x_c.device, dtype=torch.float32)
            _triton_ab_scatter_add_launch(dy_c, tok_i32, w_c, dx_acc, offs_z, 0)
            dx = dx_acc.to(x_c.dtype)
        dw = None
        if ctx.needs_input_grad[3]:
            dw_buf = torch.zeros_like(w_c)
            _triton_atb_gather_launch(dy_c, x_c, tok_i32, dw_buf, offs_z, 0, gather_dy=False, gather_x=True)
            dw = dw_buf.to(ctx.orig_w_dtype) if dw_buf.dtype != ctx.orig_w_dtype else dw_buf
        return dx, None, None, dw


class _TritonGroupedScatterAddLinear(torch.autograd.Function):
    """Scatter-add-in-kernel grouped linear: Out_fp32[tokens[m]] += H[m] @ W[e]^T (zero values buffer)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        tokens: torch.Tensor,
        offs: torch.Tensor,
        w_all: torch.Tensor,
        n_tokens: int,
    ) -> torch.Tensor:
        h_c = h.contiguous()
        tok_i32 = tokens.to(dtype=torch.int32).contiguous()
        offs_z = F.pad(offs.to(dtype=torch.int32).contiguous(), (1, 0), value=0)
        w_c = w_all if w_all.dtype == h_c.dtype else w_all.to(h_c.dtype)
        out_fp32 = torch.zeros((int(n_tokens), w_c.shape[1]), device=h_c.device, dtype=torch.float32)
        _triton_ab_scatter_add_launch(h_c, tok_i32, w_c.transpose(1, 2), out_fp32, offs_z, 0)
        ctx.save_for_backward(h_c, tok_i32, offs_z, w_c)
        ctx.orig_w_dtype = w_all.dtype
        return out_fp32

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_c, tok_i32, offs_z, w_c = ctx.saved_tensors
        dy_tok = grad_out.contiguous().to(h_c.dtype)
        dh = None
        if ctx.needs_input_grad[0]:
            dh = torch.empty_like(h_c)
            _triton_gather_ab_launch(dy_tok, tok_i32, w_c, dh, offs_z, 0)
        dw = None
        if ctx.needs_input_grad[3]:
            dw_buf = torch.zeros_like(w_c)
            _triton_atb_gather_launch(dy_tok, h_c, tok_i32, dw_buf, offs_z, 0, gather_dy=True, gather_x=False)
            dw = dw_buf.to(ctx.orig_w_dtype) if dw_buf.dtype != ctx.orig_w_dtype else dw_buf
        return dh, None, None, dw, None


class _TritonFusedNormSwiGLUGate(torch.autograd.Function):
    """Fused SwiGLU + L2-Normalize + scalar gate with analytic backward in FP32 registers."""

    @staticmethod
    def forward(ctx, ug_out: torch.Tensor, g_sorted: torch.Tensor, eps: float) -> torch.Tensor:
        _, triton, _ = _load_triton()
        kernels = _get_triton_grouped_kernels()
        assert kernels is not None
        fwd_kernel = kernels[5]
        ug_c = ug_out.contiguous()
        g_c = g_sorted.reshape(-1).contiguous()
        m_rows = int(ug_c.shape[0])
        r_dim = int(ug_c.shape[1]) // 2
        h = torch.empty((m_rows, r_dim), device=ug_c.device, dtype=ug_c.dtype)
        if m_rows > 0:
            block_m = 32
            block_r = int(triton.next_power_of_2(r_dim))
            grid = (_cdiv(m_rows, block_m),)
            fwd_kernel[grid](
                ug_c,
                g_c,
                h,
                m_rows,
                R=r_dim,
                stride_ug_m=ug_c.stride(0),
                stride_h_m=h.stride(0),
                eps=float(eps),
                BLOCK_M=block_m,
                BLOCK_R=block_r,
                num_warps=4,
            )
        ctx.save_for_backward(ug_c, g_c)
        ctx.eps = float(eps)
        ctx.g_shape = g_sorted.shape
        return h

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor):
        _, triton, _ = _load_triton()
        kernels = _get_triton_grouped_kernels()
        assert kernels is not None
        bwd_kernel = kernels[6]
        ug_c, g_c = ctx.saved_tensors
        dh_c = grad_h.contiguous()
        m_rows = int(ug_c.shape[0])
        r_dim = int(ug_c.shape[1]) // 2
        dug = torch.empty_like(ug_c)
        dg = torch.empty_like(g_c)
        if m_rows > 0:
            block_m = 32
            block_r = int(triton.next_power_of_2(r_dim))
            grid = (_cdiv(m_rows, block_m),)
            bwd_kernel[grid](
                ug_c,
                g_c,
                dh_c,
                dug,
                dg,
                m_rows,
                R=r_dim,
                stride_ug_m=ug_c.stride(0),
                stride_dh_m=dh_c.stride(0),
                stride_dug_m=dug.stride(0),
                eps=ctx.eps,
                BLOCK_M=block_m,
                BLOCK_R=block_r,
                num_warps=4,
            )
        return (
            dug if ctx.needs_input_grad[0] else None,
            dg.view(ctx.g_shape) if ctx.needs_input_grad[1] else None,
            None,
        )


def fused_norm_swiglu_gate(
    ug_out: torch.Tensor,
    g_sorted: torch.Tensor,
    *,
    eps: float = 1e-6,
    backend: str = "auto",
) -> torch.Tensor:
    """Compute ``normalize(silu(a2) * a1, eps) * g_sorted`` in one fused Triton kernel on CUDA."""
    r_dim = int(ug_out.shape[-1]) // 2
    det = torch.are_deterministic_algorithms_enabled()
    if (
        ug_out.is_cuda
        and not det
        and backend != "pytorch"
        and r_dim <= 1024
        and _get_triton_grouped_kernels() is not None
    ):
        return _TritonFusedNormSwiGLUGate.apply(ug_out, g_sorted, float(eps))
    a1, a2 = ug_out.chunk(2, dim=-1)
    z_hat = F.normalize(F.silu(a2.float()) * a1.float(), p=2.0, dim=-1, eps=eps)
    return (z_hat * g_sorted.reshape(-1, 1).float()).to(ug_out.dtype)


def grouped_linear_gather(
    x_tok: torch.Tensor,
    tokens: torch.Tensor,
    offs: torch.Tensor,
    w_all: torch.Tensor,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Gather-in-kernel grouped linear: ``Y[m] = X_tok[tokens[m]] @ W[e]^T``."""
    m_total = int(tokens.shape[0])
    if m_total == 0:
        return x_tok.new_empty((0, w_all.shape[1]))
    n_dim = int(w_all.shape[1])
    k_dim = int(w_all.shape[2])
    det = torch.are_deterministic_algorithms_enabled()
    if (
        x_tok.is_cuda
        and not det
        and backend in ("auto", "triton")
        and n_dim >= 16
        and k_dim >= 16
        and _get_triton_grouped_kernels() is not None
    ):
        return _TritonGroupedGatherLinear.apply(x_tok, tokens, offs, w_all)
    x_sorted = x_tok.index_select(0, tokens.long())
    return grouped_linear_packed(x_sorted, offs, w_all, backend=backend)


def grouped_linear_scatter_add(
    h: torch.Tensor,
    tokens: torch.Tensor,
    offs: torch.Tensor,
    w_all: torch.Tensor,
    n_tokens: int,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Scatter-add-in-kernel grouped linear: ``Out_fp32[tokens[m]] += H[m] @ W[e]^T``."""
    n_dim = int(w_all.shape[1])
    k_dim = int(w_all.shape[2])
    acc_dtype = torch.float32 if (h.is_cuda and h.dtype in (torch.bfloat16, torch.float16)) else h.dtype
    if h.shape[0] == 0:
        return torch.zeros((int(n_tokens), n_dim), device=h.device, dtype=acc_dtype)
    det = torch.are_deterministic_algorithms_enabled()
    if (
        h.is_cuda
        and not det
        and backend in ("auto", "triton")
        and n_dim >= 16
        and k_dim >= 16
        and _get_triton_grouped_kernels() is not None
    ):
        return _TritonGroupedScatterAddLinear.apply(h, tokens, offs, w_all, int(n_tokens))
    values = grouped_linear_packed(h, offs, w_all, backend=backend)
    out = torch.zeros((int(n_tokens), n_dim), device=h.device, dtype=acc_dtype)
    out.index_add_(0, tokens.long(), values.to(acc_dtype))
    return out


class _ChunkedLinearCEZLoss(torch.autograd.Function):
    """Memory-efficient chunked fused Linear + Cross-Entropy + Z-Loss (no full [N, V] logits)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        target_weights: torch.Tensor | None,
        ignore_index: int,
        chunk_size: int,
        return_per_token_ce: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows = int(hidden.shape[0])
        vocab_size = int(weight.shape[0])
        device = hidden.device
        mm_dtype = (
            torch.get_autocast_dtype("cuda")
            if (hidden.is_cuda and torch.is_autocast_enabled())
            else hidden.dtype
        )
        w_mm = weight.to(mm_dtype)
        tgt_flat = targets.reshape(-1)

        if target_weights is None:
            valid_all = tgt_flat != ignore_index
            w_sum = valid_all.float().sum()
            z_cnt = w_sum
        else:
            w_eff_all = target_weights.reshape(-1).float() * (tgt_flat != ignore_index).float()
            w_sum = w_eff_all.sum()
            z_cnt = (w_eff_all > 0).float().sum()

        # Preserve exact positive fractional weight denominators (only guard 0.0 against div-by-zero).
        ce_denom = torch.where(w_sum > 0, w_sum, torch.ones_like(w_sum))
        z_denom = torch.where(z_cnt > 0, z_cnt, torch.ones_like(z_cnt))
        ce_num = torch.zeros((), device=device, dtype=torch.float32)
        z_num = torch.zeros((), device=device, dtype=torch.float32)
        per_tok_ce = (
            torch.zeros((n_rows,), device=device, dtype=torch.float32)
            if return_per_token_ce
            else torch.empty((0,), device=device, dtype=torch.float32)
        )

        step = max(1, int(chunk_size))
        for s in range(0, n_rows, step):
            e = min(n_rows, s + step)
            h_c = hidden[s:e].to(mm_dtype)
            t_c = tgt_flat[s:e]
            logits_c = F.linear(h_c, w_mm).float()
            lse_c = torch.logsumexp(logits_c, dim=-1)
            safe_t = t_c.clamp(min=0, max=vocab_size - 1)
            tgt_logit = logits_c.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
            ce_c = lse_c - tgt_logit
            valid_c = t_c != ignore_index
            if target_weights is None:
                v_f = valid_c.float()
                ce_num = ce_num + (ce_c * v_f).sum()
                z_num = z_num + (lse_c.square() * v_f).sum()
            else:
                w_c = target_weights.reshape(-1)[s:e].float() * valid_c.float()
                v_f = (w_c > 0).float()
                ce_num = ce_num + (ce_c * w_c).sum()
                z_num = z_num + (lse_c.square() * v_f).sum()
            if return_per_token_ce:
                per_tok_ce[s:e] = ce_c * valid_c.float()

        ce_loss = ce_num / ce_denom
        z_loss = z_num / z_denom
        ctx.save_for_backward(hidden, weight, tgt_flat, target_weights if target_weights is not None else torch.empty(0, device=device))
        ctx.has_weights = target_weights is not None
        ctx.ce_denom = ce_denom
        ctx.z_denom = z_denom
        ctx.mm_dtype = mm_dtype
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_size = step
        ctx.mark_non_differentiable(per_tok_ce)
        return ce_loss, z_loss, per_tok_ce

    @staticmethod
    def backward(ctx, grad_ce: torch.Tensor | None, grad_z: torch.Tensor | None, _grad_pt: torch.Tensor | None):
        hidden, weight, tgt_flat, tw_saved = ctx.saved_tensors
        target_weights = tw_saved.reshape(-1) if ctx.has_weights else None
        n_rows = int(hidden.shape[0])
        vocab_size = int(weight.shape[0])
        device = hidden.device
        mm_dtype = ctx.mm_dtype
        ignore_index = ctx.ignore_index
        ce_denom = ctx.ce_denom
        z_denom = ctx.z_denom

        g_ce = grad_ce.float() if grad_ce is not None else torch.zeros((), device=device, dtype=torch.float32)
        g_z = grad_z.float() if grad_z is not None else torch.zeros((), device=device, dtype=torch.float32)

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        dh = torch.empty_like(hidden) if need_dh else None
        dw_acc = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        w_mm = weight.to(mm_dtype)

        step = ctx.chunk_size
        for s in range(0, n_rows, step):
            e = min(n_rows, s + step)
            h_c = hidden[s:e].to(mm_dtype)
            t_c = tgt_flat[s:e]
            logits_c = F.linear(h_c, w_mm).float()
            lse_c = torch.logsumexp(logits_c, dim=-1)
            probs_c = torch.exp(logits_c - lse_c.unsqueeze(-1))

            valid_c = t_c != ignore_index
            if target_weights is None:
                v_f = valid_c.float()
                alpha_c = g_ce * (v_f / ce_denom)
                beta_c = g_z * (v_f * (2.0 * lse_c) / z_denom)
            else:
                w_c = target_weights[s:e].float() * valid_c.float()
                v_f = (w_c > 0).float()
                alpha_c = g_ce * (w_c / ce_denom)
                beta_c = g_z * (v_f * (2.0 * lse_c) / z_denom)

            probs_c.mul_((alpha_c + beta_c).unsqueeze(-1))
            safe_t = t_c.clamp(min=0, max=vocab_size - 1)
            probs_c.scatter_add_(-1, safe_t.unsqueeze(-1), -alpha_c.unsqueeze(-1))

            dlogits_mm = probs_c.to(mm_dtype)
            if dh is not None:
                dh[s:e] = torch.matmul(dlogits_mm, w_mm).to(hidden.dtype)
            if dw_acc is not None:
                dw_acc.add_(torch.matmul(dlogits_mm.transpose(0, 1), h_c).float())

        dw = dw_acc.to(weight.dtype) if dw_acc is not None else None
        return dh, dw, None, None, None, None, None


def chunked_linear_ce_zloss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    target_weights: torch.Tensor | None = None,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    return_per_token_ce: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact Linear + Cross-Entropy + Z-Loss in row chunks without full [N, V] logits."""
    return _ChunkedLinearCEZLoss.apply(
        hidden.reshape(-1, hidden.shape[-1]),
        weight,
        targets.reshape(-1),
        target_weights,
        int(ignore_index),
        int(chunk_size),
        bool(return_per_token_ce),
    )


class _NativeGroupedMMLinear(torch.autograd.Function):
    """Differentiable wrapper around PyTorch native CUTLASS/cuBLAS ``torch._grouped_mm``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, offs: torch.Tensor, w_all: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        offs_i32 = offs.to(dtype=torch.int32).contiguous()
        w_c = (w_all if w_all.dtype == x_c.dtype else w_all.to(x_c.dtype)).contiguous()
        out = torch._grouped_mm(x_c, w_c.transpose(1, 2), offs=offs_i32)
        ctx.save_for_backward(x_c, offs_i32, w_c)
        ctx.orig_w_dtype = w_all.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, offs_i32, w_c = ctx.saved_tensors
        dy_c = grad_out.contiguous().to(x_c.dtype)
        dx = torch._grouped_mm(dy_c, w_c, offs=offs_i32) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[2]:
            dw = torch._grouped_mm(dy_c.transpose(0, 1), x_c, offs=offs_i32)
            if dw.dtype != ctx.orig_w_dtype:
                dw = dw.to(ctx.orig_w_dtype)
        return dx, None, dw


def _pytorch_grouped_linear(x: torch.Tensor, offs: torch.Tensor, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Reference zero-dependency PyTorch grouped linear (exact mathematical parity)."""
    w_all = weights[0] if len(weights) == 1 else torch.cat(weights, dim=0)
    w_all = w_all.to(x.dtype)
    n_dim = w_all.shape[1]
    out = x.new_empty((x.shape[0], n_dim))
    ends = offs.tolist()
    prev = 0
    for e, end in enumerate(ends):
        if end > prev:
            out[prev:end] = F.linear(x[prev:end], w_all[e])
        prev = end
    return out


def _resolve_matmul_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def grouped_linear_packed(
    x: torch.Tensor,
    offs: torch.Tensor,
    w_all: torch.Tensor,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Apply per-unit linear projection using a pre-packed 3D weight bank ``[E, N, K]``.

    Designed for zero-redundancy multi-step reuse across recurrent SRG steps:
    ``w_all`` is cast/concatenated once per forward pass and reused across all steps.
    Prefers single-launch Triton Grouped GEMM in ``auto`` mode because PyTorch's
    ``torch._grouped_mm`` falls back to per-group kernel launches on SM89 (L40S).
    """
    if x.shape[0] == 0:
        return x.new_empty((0, w_all.shape[1]))
    n_dim = int(w_all.shape[1])
    k_dim = int(w_all.shape[2])
    det = torch.are_deterministic_algorithms_enabled()
    on_cuda = x.is_cuda and not det

    if on_cuda and backend == "grouped_mm":
        if (
            x.dtype in (torch.bfloat16, torch.float16)
            and n_dim % 8 == 0
            and k_dim % 8 == 0
            and has_native_grouped_mm(x.device, x.dtype)
        ):
            return _NativeGroupedMMLinear.apply(x, offs, w_all)
        # Never fall back to O(E) Python loop on CUDA when Triton is available.
        if n_dim >= 16 and k_dim >= 16 and _get_triton_grouped_kernels() is not None:
            return _TritonMultiPageGroupedLinear.apply(x, offs, w_all)

    if on_cuda and backend in ("auto", "triton"):
        if n_dim >= 16 and k_dim >= 16 and _get_triton_grouped_kernels() is not None:
            return _TritonMultiPageGroupedLinear.apply(x, offs, w_all)

    if on_cuda and backend == "auto":
        if (
            x.dtype in (torch.bfloat16, torch.float16)
            and n_dim % 8 == 0
            and k_dim % 8 == 0
            and has_native_grouped_mm(x.device, x.dtype)
        ):
            return _NativeGroupedMMLinear.apply(x, offs, w_all)

    return _pytorch_grouped_linear(x, offs, (w_all,))


def grouped_linear_pages(
    x: torch.Tensor,
    offs: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Apply per-unit linear projections across one or more unfrozen UnitPages.

    Parameters
    ----------
    x:
        Sorted input rows ``[M_total, K]``.
    offs:
        Cumulative end offset per global unit ``[sum_p page_size]`` (int32/int64).
    weights:
        Per-page weight tensors each shaped ``[page_size, N, K]``.
    backend:
        ``"auto" | "triton" | "grouped_mm" | "pytorch"``.
    """
    if x.shape[0] == 0:
        return x.new_empty((0, weights[0].shape[1]))
    n_dim = int(weights[0].shape[1])
    k_dim = int(weights[0].shape[2])
    det = torch.are_deterministic_algorithms_enabled()
    on_cuda = x.is_cuda and not det

    if on_cuda and backend == "grouped_mm":
        if (
            x.dtype in (torch.bfloat16, torch.float16)
            and n_dim % 8 == 0
            and k_dim % 8 == 0
            and has_native_grouped_mm(x.device, x.dtype)
        ):
            w_all = weights[0] if len(weights) == 1 else torch.cat(weights, dim=0)
            return _NativeGroupedMMLinear.apply(x, offs, w_all)
        if n_dim >= 16 and k_dim >= 16 and _get_triton_grouped_kernels() is not None:
            return _TritonMultiPageGroupedLinear.apply(x, offs, *weights)

    if on_cuda and backend in ("auto", "triton"):
        if n_dim >= 16 and k_dim >= 16 and _get_triton_grouped_kernels() is not None:
            return _TritonMultiPageGroupedLinear.apply(x, offs, *weights)

    if on_cuda and backend == "auto":
        if (
            x.dtype in (torch.bfloat16, torch.float16)
            and n_dim % 8 == 0
            and k_dim % 8 == 0
            and has_native_grouped_mm(x.device, x.dtype)
        ):
            w_all = weights[0] if len(weights) == 1 else torch.cat(weights, dim=0)
            return _NativeGroupedMMLinear.apply(x, offs, w_all)

    return _pytorch_grouped_linear(x, offs, weights)


def can_use_fast_grouped_unit_kernel(
    x: torch.Tensor,
    pages: Any,
    *,
    backend: str,
    d_model: int,
    d_routing: int,
    unit_rank: int,
) -> bool:
    """Return True when the zero-sync grouped unit kernel path should run on this pool."""
    if backend == "pytorch" or not x.is_cuda or torch.are_deterministic_algorithms_enabled():
        return False
    if any(p.is_int8_frozen or p.U is None for p in pages):
        return False
    eff_dtype = _resolve_matmul_dtype(x)
    if backend == "grouped_mm":
        return (
            eff_dtype in (torch.bfloat16, torch.float16)
            and d_model % 8 == 0
            and d_routing % 8 == 0
            and unit_rank % 8 == 0
            and has_native_grouped_mm(x.device, eff_dtype)
        )
    if backend == "triton":
        return d_model >= 16 and d_routing >= 16 and unit_rank >= 16 and has_triton_cuda()
    # "auto": accept either native grouped_mm (preferred) or Triton
    gmm_ok = (
        eff_dtype in (torch.bfloat16, torch.float16)
        and d_model % 8 == 0
        and d_routing % 8 == 0
        and unit_rank % 8 == 0
        and has_native_grouped_mm(x.device, eff_dtype)
    )
    triton_ok = d_model >= 16 and d_routing >= 16 and unit_rank >= 16 and has_triton_cuda()
    return gmm_ok or triton_ok


# ---------------------------------------------------------------------------
# FLA Triton Gated DeltaNet Backend (exact scale=1.0 parity with SRG)
# ---------------------------------------------------------------------------


def _resolve_fla_dtypes(
    fn: Any,
    meta: dict[str, bool],
    device: torch.device,
    target_dtype: torch.dtype | None,
) -> tuple[torch.dtype, torch.dtype]:
    """Probe the fastest supported (qkv_dtype, beta_dtype) pair for FLA once per GPU/dtype."""
    if target_dtype not in (torch.bfloat16, torch.float16):
        return torch.float32, torch.float32
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(idx), target_dtype)
    cached = _FLA_DTYPE_CACHE.get(key)
    if cached is not None:
        return cached
    # Try BF16/FP16 QKV with FP32 beta first, then matching beta dtype, then FP32 fallback.
    for qkv_dt, beta_dt in ((target_dtype, torch.float32), (target_dtype, target_dtype), (torch.float32, torch.float32)):
        try:
            q_p = torch.zeros((1, 16, 2, 16), device=device, dtype=qkv_dt)
            g_p = torch.zeros((1, 16, 2), device=device, dtype=torch.float32)
            b_p = torch.zeros((1, 16, 2), device=device, dtype=beta_dt)
            kw: dict[str, Any] = {"scale": 1.0, "output_final_state": False}
            if meta.get("has_head_first", False):
                kw["head_first"] = False
            _ = fn(q_p, q_p, q_p, g_p, b_p, **kw)
            _FLA_DTYPE_CACHE[key] = (qkv_dt, beta_dt)
            return qkv_dt, beta_dt
        except Exception:
            continue
    _FLA_DTYPE_CACHE[key] = (torch.float32, torch.float32)
    return torch.float32, torch.float32


def try_fla_gated_delta_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    doc_ids: torch.Tensor | None,
    *,
    need_final_state: bool,
    zero_initial_state: bool = False,
    compute_dtype: torch.dtype | None = None,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run ``fla.ops.gated_delta_rule.chunk_gated_delta_rule`` with exact SRG math if available.

    Uses BF16/FP16 Tensor Cores for Q/K/V when ``compute_dtype`` is BF16/FP16 while keeping
    decay ``g`` in FP32 for recurrence stability. Returns ``None`` when unavailable or
    unsupported so the caller falls back transparently to ``_chunkwise_delta_recurrence``.
    """
    if backend == "pytorch" or not q.is_cuda or torch.are_deterministic_algorithms_enabled():
        return None
    ok, fn, meta = _load_fla()
    if not ok or not meta.get("has_scale", False):
        return None

    bsz, n_h, seq_len, d_h = q.shape
    if seq_len < 16:
        return None

    qkv_dt, beta_dt = _resolve_fla_dtypes(fn, meta, q.device, compute_dtype)

    # Handle packed multi-document boundaries via cu_seqlens when starting from zero state (training).
    has_docs = doc_ids is not None
    if has_docs:
        if not meta.get("has_cu_seqlens", False) or need_final_state or not zero_initial_state:
            return None
        # Flatten (B, T) into (1, B*T) and mark every batch start and doc_id transition in cu_seqlens.
        total_t = bsz * seq_len
        flat_docs = doc_ids.reshape(bsz, seq_len)
        starts = torch.zeros((bsz, seq_len), device=q.device, dtype=torch.bool)
        starts[:, 0] = True
        if seq_len > 1:
            starts[:, 1:] = flat_docs[:, 1:] != flat_docs[:, :-1]
        seg_starts = torch.nonzero(starts.reshape(-1), as_tuple=False).squeeze(-1).to(torch.int32)
        cu_seqlens = torch.cat([seg_starts, torch.tensor([total_t], device=q.device, dtype=torch.int32)])
        q_in = q.transpose(1, 2).reshape(1, total_t, n_h, d_h).to(qkv_dt).contiguous()
        k_in = k.transpose(1, 2).reshape(1, total_t, n_h, d_h).to(qkv_dt).contiguous()
        v_in = v.transpose(1, 2).reshape(1, total_t, n_h, d_h).to(qkv_dt).contiguous()
        g_in = log_alpha.transpose(1, 2).reshape(1, total_t, n_h).float().contiguous()
        b_in = beta.transpose(1, 2).reshape(1, total_t, n_h).to(beta_dt).contiguous()
        kwargs: dict[str, Any] = {
            "scale": 1.0,
            "initial_state": None,
            "output_final_state": False,
            "cu_seqlens": cu_seqlens,
        }
        if meta.get("has_head_first", False):
            kwargs["head_first"] = False
        try:
            out_flat, _ = fn(q_in, k_in, v_in, g_in, b_in, **kwargs)
        except Exception:
            return None
        out = out_flat.view(bsz, seq_len, n_h, d_h).transpose(1, 2).to(q.dtype).contiguous()
        return out, state

    q_in = q.transpose(1, 2).to(qkv_dt).contiguous()
    k_in = k.transpose(1, 2).to(qkv_dt).contiguous()
    v_in = v.transpose(1, 2).to(qkv_dt).contiguous()
    g_in = log_alpha.transpose(1, 2).float().contiguous()
    b_in = beta.transpose(1, 2).to(beta_dt).contiguous()
    kwargs = {
        "scale": 1.0,
        "initial_state": state.contiguous(),
        "output_final_state": need_final_state,
    }
    if meta.get("has_head_first", False):
        kwargs["head_first"] = False
    try:
        out_t, final_state = fn(q_in, k_in, v_in, g_in, b_in, **kwargs)
    except Exception:
        return None
    out = out_t.transpose(1, 2).to(q.dtype).contiguous()
    return out, (final_state if final_state is not None else state)
