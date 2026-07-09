"""Selective State-Space Model (Mamba S6) core.

The paper's specialist branch (VMamba) is built on Mamba's selective scan
(Eq. 2 in the paper, with input-dependent A_bar, B_bar, C). The official
``mamba_ssm`` CUDA kernel cannot be compiled on native Windows, so this module
provides a *pure-PyTorch* selective scan that is mathematically identical to the
reference recurrence:

    h_k = exp(delta_k * A) * h_{k-1} + (delta_k * B_k) * x_k
    y_k = C_k . h_k + D * x_k

Two implementations are provided:

* ``_selective_scan_sequential`` -- a simple, obviously-correct O(L) reference.
* ``_selective_scan_chunked``    -- a chunk-parallel scan that reduces the number
  of Python-level iterations from ``L`` to ``chunk + L/chunk`` so long visual
  sequences (thousands of tokens) are tractable on a GPU.

Both are verified to agree to floating point tolerance in ``self_test`` (run this
file directly). If the official ``mamba_ssm`` package *is* importable (e.g. on
Linux/WSL) it is used automatically for maximum speed.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # Prefer the official fused CUDA kernel when it is actually available.
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _official_scan  # type: ignore

    _HAS_MAMBA_SSM = True
except Exception:  # pragma: no cover - the common case on Windows.
    _official_scan = None
    _HAS_MAMBA_SSM = False


def _selective_scan_sequential(
    u: torch.Tensor,        # (B, D, L)  input x
    delta: torch.Tensor,    # (B, D, L)  timescale (already softplus-positive)
    A: torch.Tensor,        # (D, N)     state matrix (negative real)
    B: torch.Tensor,        # (B, N, L)  input projection
    C: torch.Tensor,        # (B, N, L)  output projection
    D: Optional[torch.Tensor] = None,  # (D,)
) -> torch.Tensor:
    """Reference implementation. Returns y with shape (B, D, L)."""
    batch, dim, length = u.shape
    n = A.shape[1]
    A = A.view(1, dim, 1, n)                                      # broadcast dims
    # Discretize: dA = exp(delta * A)  -> (B, D, L, N)
    dA = torch.exp(delta.unsqueeze(-1) * A)                       # (B, D, L, N)
    dB_u = delta.unsqueeze(-1) * B.transpose(1, 2).unsqueeze(1) * u.unsqueeze(-1)
    # dB_u: (B, D, L, N)
    h = u.new_zeros((batch, dim, n))
    ys = []
    for k in range(length):
        h = dA[:, :, k] * h + dB_u[:, :, k]                       # (B, D, N)
        y_k = torch.einsum("bdn,bn->bd", h, C[:, :, k])          # (B, D)
        ys.append(y_k)
    y = torch.stack(ys, dim=-1)                                   # (B, D, L)
    if D is not None:
        y = y + u * D.view(1, -1, 1)
    return y


def _selective_scan_chunked(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    chunk: int = 256,
) -> torch.Tensor:
    """Chunk-parallel scan, numerically equivalent to the sequential version.

    We split the length dimension into chunks. Inside every chunk the linear
    recurrence is unrolled with a short Python loop (vectorised across *all*
    chunks at once); the per-chunk carry states are then combined with a second
    short loop across chunks. Total python iterations ~= chunk + n_chunks.
    """
    batch, dim, length = u.shape
    n = A.shape[1]
    A = A.view(1, dim, 1, n)                                      # broadcast dims

    dA = torch.exp(delta.unsqueeze(-1) * A)                       # (B, D, L, N)
    dB_u = delta.unsqueeze(-1) * B.transpose(1, 2).unsqueeze(1) * u.unsqueeze(-1)

    pad = (chunk - length % chunk) % chunk
    if pad:
        dA = F.pad(dA, (0, 0, 0, pad), value=1.0)                # identity transition
        dB_u = F.pad(dB_u, (0, 0, 0, pad), value=0.0)
    total = length + pad
    n_chunks = total // chunk

    dA_c = dA.view(batch, dim, n_chunks, chunk, n)
    dBu_c = dB_u.view(batch, dim, n_chunks, chunk, n)

    # --- intra-chunk scan (zero initial state), vectorised over chunks --------
    h = u.new_zeros((batch, dim, n_chunks, n))
    local_states = []        # state after each step, assuming h0 = 0
    cum_A = u.new_ones((batch, dim, n_chunks, n))  # product of dA within chunk
    for t in range(chunk):
        h = dA_c[:, :, :, t] * h + dBu_c[:, :, :, t]
        local_states.append(h)
        cum_A = cum_A * dA_c[:, :, :, t]
    local_states = torch.stack(local_states, dim=3)              # (B,D,nc,chunk,N)

    # --- inter-chunk carry propagation ---------------------------------------
    # carry[c] = state entering chunk c. carry[0] = 0.
    carries = [u.new_zeros((batch, dim, n))]
    for c in range(n_chunks):
        # state leaving chunk c = cum_A[c] * carry[c] + local_states[...,-1]
        leave = cum_A[:, :, c] * carries[-1] + local_states[:, :, c, -1]
        carries.append(leave)
    carry_in = torch.stack(carries[:-1], dim=2)                  # (B,D,nc,N)

    # Inclusive prefix product P_t = prod_{i=0..t} dA_i multiplies the carry:
    #   h_t = P_t * carry_in + local_t
    cumA_incl = torch.cumprod(dA_c, dim=3)                       # (B,D,nc,chunk,N)
    full_states = local_states + cumA_incl * carry_in.unsqueeze(3)

    full_states = full_states.reshape(batch, dim, total, n)[:, :, :length]
    y = torch.einsum("bdln,bnl->bdl", full_states, C)
    if D is not None:
        y = y + u * D.view(1, -1, 1)
    return y


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = True,
    chunk: int = 0,
) -> torch.Tensor:
    """Dispatch to the best available selective-scan implementation.

    Shapes follow the ``mamba_ssm`` convention:
        u, delta : (B, D, L)
        A        : (D, N)
        B, C     : (B, N, L)
        D        : (D,)
    """
    if delta_bias is not None:
        delta = delta + delta_bias.view(1, -1, 1)
    if delta_softplus:
        delta = F.softplus(delta)

    if _HAS_MAMBA_SSM and u.is_cuda:
        # Official kernel expects raw delta (it applies softplus itself), so undo.
        # Simpler: call it directly with pre-softplus handling disabled here.
        return _official_scan(u, delta, A, B, C, D, z=None, delta_bias=None,
                              delta_softplus=False, return_last_state=False)

    length = u.shape[-1]
    if chunk <= 0:
        # Balance intra-chunk (len ``chunk``) vs inter-chunk (len ``L/chunk``)
        # python iterations: minimised near sqrt(L).
        chunk = int(max(16, min(128, round(length ** 0.5))))
    if length <= chunk:
        return _selective_scan_sequential(u, delta, A, B, C, D)
    return _selective_scan_chunked(u, delta, A, B, C, D, chunk=chunk)


class SelectiveSSM(nn.Module):
    """A single 1-D Mamba-style selective SSM block (S6).

    Given a token sequence (B, L, d_model) it produces (B, L, d_model). Used as
    the directional scan primitive inside the VMamba SS2D module.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dt_rank: Optional[int] = None):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = dt_rank or max(1, math.ceil(d_model / 16))

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # A parameter (negative, via log-space), D skip parameter.
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, d_model)
        b, l, _ = x.shape
        xz = self.in_proj(x)                                    # (B, L, 2*d_inner)
        x_in, z = xz.chunk(2, dim=-1)

        x_in = x_in.transpose(1, 2)                            # (B, d_inner, L)
        x_in = self.conv1d(x_in)[..., :l]
        x_in = F.silu(x_in)

        x_dbl = self.x_proj(x_in.transpose(1, 2))             # (B, L, dt_rank+2N)
        dt, B_, C_ = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        # Apply dt_proj *weight only*; its bias is folded into the scan as
        # ``delta_bias`` (added before softplus), matching official Mamba.
        dt = F.linear(dt, self.dt_proj.weight).transpose(1, 2)  # (B, d_inner, L)
        B_ = B_.transpose(1, 2)                                # (B, N, L)
        C_ = C_.transpose(1, 2)                                # (B, N, L)

        A = -torch.exp(self.A_log)                             # (d_inner, N)
        y = selective_scan(x_in, dt, A, B_, C_, self.D,
                           delta_bias=self.dt_proj.bias, delta_softplus=True)
        y = y.transpose(1, 2)                                  # (B, L, d_inner)
        y = y * F.silu(z)
        return self.out_proj(y)


def self_test() -> None:
    """Verify chunked == sequential to floating-point tolerance."""
    torch.manual_seed(0)
    B, Dc, L, N = 2, 8, 1000, 16
    u = torch.randn(B, Dc, L)
    delta = F.softplus(torch.randn(B, Dc, L))
    A = -torch.exp(torch.randn(Dc, N))
    Bm = torch.randn(B, N, L)
    Cm = torch.randn(B, N, L)
    Dm = torch.randn(Dc)
    y_seq = _selective_scan_sequential(u, delta, A, Bm, Cm, Dm)
    y_chk = _selective_scan_chunked(u, delta, A, Bm, Cm, Dm, chunk=128)
    err = (y_seq - y_chk).abs().max().item()
    print(f"[ssm] mamba_ssm available: {_HAS_MAMBA_SSM}")
    print(f"[ssm] max|sequential - chunked| = {err:.3e}")
    assert err < 1e-3, "chunked selective scan diverged from reference!"
    print("[ssm] OK: chunked scan matches reference.")


if __name__ == "__main__":
    self_test()
