# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
Energy-Balanced Selective Memory for Gated DeltaNet.

Instead of operating in the full d_k-dimensional key space, this module
identifies the most important subspace by computing a balanced energy
operator from key (write) and query (read) covariances:

    P_t = EMA of k_t k_t^T   (write energy)
    Q_t = EMA of q_t q_t^T   (read energy)
    B_t = P_t^{1/2} Q_t P_t^{1/2}   (balanced energy)

The top-r eigenvectors of B_t define a projection Pi onto directions
that are both frequently written and frequently read. Keys and queries
are projected into this subspace before the standard gated delta rule
update, reducing collisions and improving retrieval quality.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math

from fla.modules import FusedRMSNormSwishGate, RMSNorm, ShortConvolution
from fla.modules.activations import ACT2FN
from .gated_delta_rule_ops import chunk_gated_delta_rule

if TYPE_CHECKING:
    from fla.models.utils import Cache

try:
    from fla.modules.l2norm import l2_norm as l2_norm_fn
except ImportError:
    from fla.modules.l2norm import l2_norm_fn


class EnergyProjection(nn.Module):
    """
    Computes the energy-balanced projection matrix from key/query statistics.

    Maintains EMA covariance matrices P (keys) and Q (queries), computes the
    balanced operator B = P^{1/2} Q P^{1/2}, and projects keys/queries onto
    the top-r eigenvectors of B.

    Args:
        num_heads: Number of attention heads.
        head_dim: Dimension of each head's key/query.
        rank: Fixed rank r for the projection. If None, uses adaptive rank.
        energy_threshold: For adaptive rank, fraction of total energy to discard.
            The rank r is chosen so that the discarded tail energy
            sum(lambda_i, i>r) <= energy_threshold * sum(all lambda_i).
        ema_decay: Decay factor for the exponential moving average of covariances.
        recompute_interval: Recompute eigenvectors every N forward passes
            (amortizes the eigendecomposition cost). 1 = every step.
        detach_projection: If True, treat the projection as a non-differentiable
            routing decision (detach from the compute graph).
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        rank: Optional[int] = None,
        energy_threshold: float = 0.1,
        ema_decay: float = 0.99,
        recompute_interval: int = 1,
        detach_projection: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rank = rank
        self.energy_threshold = energy_threshold
        self.ema_decay = ema_decay
        self.recompute_interval = recompute_interval
        self.detach_projection = detach_projection

        # EMA covariance buffers (per head)
        self.register_buffer(
            'P_ema', torch.zeros(num_heads, head_dim, head_dim)
        )
        self.register_buffer(
            'Q_ema', torch.zeros(num_heads, head_dim, head_dim)
        )
        # Cached projection matrix
        self.register_buffer(
            'Pi', torch.eye(head_dim).unsqueeze(0).expand(num_heads, -1, -1).clone()
        )
        # Cached eigenvalues for diagnostics
        self.register_buffer(
            'cached_eigenvalues', torch.zeros(num_heads, head_dim)
        )
        # Cached effective rank
        self.register_buffer(
            'cached_rank', torch.tensor(head_dim, dtype=torch.long)
        )
        self.register_buffer(
            'ema_initialized', torch.tensor(False, dtype=torch.bool)
        )
        self.register_buffer(
            'step_counter', torch.tensor(0, dtype=torch.long)
        )

    def _compute_covariances(
        self, k: torch.Tensor, q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute batch covariance matrices from keys and queries.

        Args:
            k: (B, H, L, D) normalized keys
            q: (B, H, L, D) normalized queries

        Returns:
            P: (H, D, D) key covariance
            Q: (H, D, D) query covariance
        """
        B, H, L, D = k.shape
        # Compute covariances: P = (1/BL) sum_{b,t} k_{b,t} k_{b,t}^T
        # Reshape for batch matmul: (B*H, L, D) -> (B*H, D, D)
        k_flat = k.reshape(B * H, L, D)
        q_flat = q.reshape(B * H, L, D)
        P = torch.bmm(k_flat.transpose(1, 2), k_flat) / L  # (B*H, D, D)
        Q = torch.bmm(q_flat.transpose(1, 2), q_flat) / L  # (B*H, D, D)
        # Average over batch
        P = P.reshape(B, H, D, D).mean(0)  # (H, D, D)
        Q = Q.reshape(B, H, D, D).mean(0)  # (H, D, D)
        return P, Q

    def _update_ema(self, P: torch.Tensor, Q: torch.Tensor):
        """Update EMA covariance estimates."""
        eta = 1.0 - self.ema_decay
        if not self.ema_initialized:
            self.P_ema.copy_(P)
            self.Q_ema.copy_(Q)
            self.ema_initialized.fill_(True)
        else:
            self.P_ema.mul_(1 - eta).add_(P, alpha=eta)
            self.Q_ema.mul_(1 - eta).add_(Q, alpha=eta)

    def _compute_balanced_energy(
        self, P: torch.Tensor, Q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute balanced energy operator B = P^{1/2} Q P^{1/2} and its
        eigendecomposition.

        Args:
            P: (H, D, D) key covariance (symmetric PSD)
            Q: (H, D, D) query covariance (symmetric PSD)

        Returns:
            eigenvalues: (H, D) in descending order
            eigenvectors: (H, D, D) corresponding eigenvectors
        """
        eps = 1e-6

        # Symmetrize to handle numerical asymmetry
        P = (P + P.transpose(-1, -2)) / 2
        Q = (Q + Q.transpose(-1, -2)) / 2

        # Add small regularization for numerical stability
        eye = torch.eye(P.shape[-1], device=P.device, dtype=P.dtype)
        P = P + eps * eye
        Q = Q + eps * eye

        # Compute P^{1/2} via eigendecomposition of P
        eigvals_P, eigvecs_P = torch.linalg.eigh(P)  # ascending order
        eigvals_P = eigvals_P.clamp(min=eps)
        # P^{1/2} = V diag(sqrt(lambda)) V^T
        P_sqrt = eigvecs_P * eigvals_P.sqrt().unsqueeze(-2)
        P_sqrt = torch.bmm(P_sqrt, eigvecs_P.transpose(-1, -2))

        # B = P^{1/2} Q P^{1/2}
        B = torch.bmm(torch.bmm(P_sqrt, Q), P_sqrt)

        # Symmetrize B
        B = (B + B.transpose(-1, -2)) / 2

        # Eigendecompose B
        eigvals_B, eigvecs_B = torch.linalg.eigh(B)  # ascending order

        # Reverse to descending order
        eigvals_B = eigvals_B.flip(-1)
        eigvecs_B = eigvecs_B.flip(-1)

        return eigvals_B, eigvecs_B

    def _select_rank(self, eigenvalues: torch.Tensor) -> int:
        """
        Select the projection rank based on eigenvalue energy distribution.

        Args:
            eigenvalues: (H, D) in descending order

        Returns:
            r: selected rank (scalar, same for all heads)
        """
        if self.rank is not None:
            return min(self.rank, eigenvalues.shape[-1])

        # Adaptive: keep enough to capture (1 - threshold) of total energy
        # eigenvalues are in descending order, all should be non-negative
        eigvals_pos = eigenvalues.clamp(min=0)
        total_energy = eigvals_pos.sum(-1, keepdim=True)  # (H, 1)
        cumulative = eigvals_pos.cumsum(-1)  # (H, D)
        # Fraction of energy captured
        frac = cumulative / total_energy.clamp(min=1e-10)
        # For each head, find min r such that frac >= (1 - threshold)
        target = 1.0 - self.energy_threshold
        # Count how many eigenvalues needed to reach target fraction
        sufficient = (frac >= target)  # (H, D) bool
        # First index where sufficient becomes True (per head)
        # If never sufficient, use full rank
        D = eigenvalues.shape[-1]
        r_per_head = torch.where(
            sufficient.any(-1),
            sufficient.float().argmax(-1) + 1,
            torch.tensor(D, device=eigenvalues.device, dtype=torch.float)
        )
        # Use max across heads to keep uniform dimension for Triton kernels
        r = int(r_per_head.max().item())
        r = max(1, min(r, D))
        return r

    def _build_projection(
        self, eigenvectors: torch.Tensor, r: int
    ) -> torch.Tensor:
        """
        Build the projection matrix Pi = U_r U_r^T.

        Args:
            eigenvectors: (H, D, D) columns are eigenvectors, descending order
            r: rank of projection

        Returns:
            Pi: (H, D, D) projection matrix
        """
        U_r = eigenvectors[..., :r]  # (H, D, r)
        Pi = torch.bmm(U_r, U_r.transpose(-1, -2))  # (H, D, D)
        return Pi

    def forward(
        self, k: torch.Tensor, q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Project keys and queries into the energy-balanced subspace.

        Args:
            k: (B, H, L, D) keys (after normalization)
            q: (B, H, L, D) queries (after normalization)

        Returns:
            k_proj: (B, H, L, D) projected keys
            q_proj: (B, H, L, D) projected queries
            info: dict with diagnostic information (eigenvalues, rank, etc.)
        """
        B, H, L, D = k.shape
        info = {}

        # Compute current batch covariances
        with torch.no_grad():
            P_batch, Q_batch = self._compute_covariances(k, q)

        self.step_counter += 1

        if self.training:
            with torch.no_grad():
                self._update_ema(P_batch, Q_batch)

        # Decide whether to recompute the projection
        should_recompute = (
            self.step_counter % self.recompute_interval == 0
            or self.step_counter <= 1
        )

        if should_recompute:
            with torch.no_grad():
                P_use = self.P_ema if self.ema_initialized else P_batch
                Q_use = self.Q_ema if self.ema_initialized else Q_batch

                eigenvalues, eigenvectors = self._compute_balanced_energy(
                    P_use, Q_use
                )
                r = self._select_rank(eigenvalues)
                Pi = self._build_projection(eigenvectors, r)

                # Cache
                self.Pi.copy_(Pi)
                self.cached_eigenvalues.copy_(eigenvalues)
                self.cached_rank.fill_(r)

        Pi = self.Pi
        info['eigenvalues'] = self.cached_eigenvalues
        info['rank'] = self.cached_rank.item()

        # Project keys and queries
        # k_proj = Pi @ k^T -> (H, D, D) @ (B, H, L, D)^T
        if self.detach_projection:
            Pi_use = Pi.detach()
        else:
            Pi_use = Pi

        # Efficient projection: k_proj[b,h,l,:] = Pi[h,:,:] @ k[b,h,l,:]
        k_proj = torch.einsum('hde,bhle->bhld', Pi_use, k)
        q_proj = torch.einsum('hde,bhle->bhld', Pi_use, q)

        return k_proj, q_proj, info


class ResidualEnergyGate(nn.Module):
    """
    Computes residual energy to optionally skip memory updates when the
    innovation is small.

    Given the innovation r_t = v_t - alpha_t * S_{t-1} k_t, the residual
    energy is E_t = ||r_t||^2. When E_t is small, the current token doesn't
    add meaningful new information and the update can be skipped (by zeroing
    beta).

    In the chunked implementation, this is approximated: we compute the
    norm of v * beta (the weighted value) and scale beta down for tokens
    where the projected information content is low.

    Args:
        num_heads: Number of attention heads.
        threshold_init: Initial threshold for the residual energy gate.
            Learnable per head.
    """

    def __init__(self, num_heads: int, threshold_init: float = 0.01):
        super().__init__()
        # Learnable threshold per head (in log space for positivity)
        self.log_threshold = nn.Parameter(
            torch.full((num_heads,), math.log(threshold_init))
        )

    def forward(
        self,
        v: torch.Tensor,
        beta: torch.Tensor,
        k: torch.Tensor,
    ) -> torch.Tensor:
        """
        Modulate beta based on the projected value energy.

        For a rough proxy of residual energy in the chunked setting, we
        measure how much new information each token contributes. Tokens
        whose value projections have very low norm get their beta scaled
        down.

        Args:
            v: (B, H, L, D_v) values
            beta: (B, H, L) write strengths
            k: (B, H, L, D_k) projected keys

        Returns:
            beta_gated: (B, H, L) modulated write strengths
        """
        # Compute per-token value energy: ||v_t||^2 * beta_t^2
        v_energy = (v * v).sum(-1)  # (B, H, L)
        # Also consider key alignment energy
        k_energy = (k * k).sum(-1)  # (B, H, L)

        # Combined token importance
        token_energy = v_energy * k_energy  # (B, H, L)

        # Threshold (per head)
        threshold = self.log_threshold.exp()  # (H,)

        # Soft gate: sigmoid scaling that smoothly attenuates beta
        # for low-energy tokens
        gate = torch.sigmoid(
            (token_energy - threshold[None, :, None]) /
            threshold[None, :, None].clamp(min=1e-8)
        )

        return beta * gate


class EnergyBalancedGatedDeltaNet(nn.Module):
    """
    Gated DeltaNet with Energy-Balanced Selective Memory.

    Extends GatedDeltaNet by projecting keys and queries into an
    energy-balanced subspace before the gated delta rule update. This
    reduces collisions in the memory matrix and improves retrieval
    quality, especially at long sequence lengths.

    The energy-balanced subspace is determined by the balanced operator:
        B = P^{1/2} Q P^{1/2}
    where P and Q are (EMA) covariance matrices of keys and queries
    respectively. The top-r eigenvectors of B capture directions that
    are both frequently written (keys) and frequently read (queries).

    Args:
        mode: Computation mode ('chunk').
        hidden_size: Model hidden dimension.
        expand_k: Key expansion factor.
        expand_v: Value expansion factor.
        num_heads: Number of attention heads.
        num_kv_heads: Number of key/value heads (for GQA).
        qk_norm: Normalization for keys/queries ('l2', 'longhorn', 'softmax').
        conv_size: Short convolution kernel size.
        conv_bias: Whether to use bias in short convolutions.
        gate_fn: Activation for the output gate.
        elementwise_affine: Whether to use affine parameters in norms.
        norm_eps: Epsilon for normalization.
        gate_logit_normalizer: Normalizer for gate logits.
        fuse_norm: Whether to fuse norm and gate operations.
        layer_idx: Index of this layer in the model.
        use_mamba_gate: Whether to use Mamba-style gating.
        use_mva: Whether to use multi-value attention.
        use_residual: Whether to add residual connection (as in Mamba2).
        use_input_gate: Whether to gate the input values.
        energy_rank: Fixed rank for the energy projection. None = adaptive.
        energy_threshold: For adaptive rank, fraction of energy to discard.
        energy_ema_decay: EMA decay for covariance tracking.
        energy_recompute_interval: Steps between projection recomputation.
        energy_detach_projection: If True, don't backprop through projection.
        use_residual_energy_gate: Whether to use the residual energy skip gate.
        residual_energy_threshold_init: Initial threshold for the skip gate.
    """

    def __init__(
        self,
        mode: str = 'chunk',
        hidden_size: int = 1024,
        expand_k: float = 0.75,
        expand_v: float = 1.5,
        num_heads: int = 9,
        num_kv_heads: Optional[int] = None,
        qk_norm: str = 'l2',
        conv_size: int = 4,
        conv_bias: bool = False,
        gate_fn: str = 'swish',
        elementwise_affine: Optional[bool] = True,
        norm_eps: float = 1e-5,
        gate_logit_normalizer: int = 16,
        fuse_norm: bool = True,
        layer_idx: int = None,
        use_mamba_gate: bool = True,
        use_mva: bool = False,
        use_residual: bool = False,
        use_input_gate: bool = False,
        # Energy balance parameters
        energy_rank: Optional[int] = None,
        energy_threshold: float = 0.1,
        energy_ema_decay: float = 0.99,
        energy_recompute_interval: int = 1,
        energy_detach_projection: bool = True,
        use_residual_energy_gate: bool = False,
        residual_energy_threshold_init: float = 0.01,
    ) -> EnergyBalancedGatedDeltaNet:
        super().__init__()

        # --- Standard GatedDeltaNet parameters ---
        self.qk_norm = qk_norm
        assert self.qk_norm in ['l2', 'longhorn', 'softmax']

        self.use_mva = use_mva
        self.mode = mode
        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.key_dim = int(hidden_size * expand_k)
        self.value_dim = int(hidden_size * expand_v)
        self.key_dim_per_group = self.key_dim // self.num_kv_groups
        self.value_dim_per_group = self.value_dim // self.num_kv_groups
        self.layer_idx = layer_idx

        assert mode in ['chunk'], f"Not supported mode `{mode}`."

        self.head_qk_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim_per_group, bias=False)
        self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)

        self.q_conv1d = ShortConvolution(
            self.key_dim, conv_size,
            activation='silu' if self.qk_norm != 'softmax' else None
        )
        self.k_conv1d = ShortConvolution(
            self.key_dim_per_group, conv_size,
            activation='silu' if self.qk_norm != 'softmax' else None
        )
        self.v_conv1d = ShortConvolution(
            self.value_dim_per_group, conv_size, activation='silu'
        )
        self.gk_proj = nn.Linear(
            hidden_size, self.num_heads, bias=not use_mamba_gate
        )
        self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=True)

        if gate_fn == 'swish' and fuse_norm:
            self.g_norm_swish_gate = FusedRMSNormSwishGate(
                self.head_v_dim, elementwise_affine, norm_eps
            )
            self.fuse_norm_and_gate = True
        else:
            self.fuse_norm_and_gate = False
            self.g_norm = RMSNorm(
                hidden_size=self.head_v_dim,
                elementwise_affine=elementwise_affine,
                eps=norm_eps
            )
            self.gate_fn = ACT2FN[gate_fn]
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)
        self.gate_logit_normalizer = gate_logit_normalizer

        self.use_mamba_gate = use_mamba_gate
        if use_mamba_gate:
            A = torch.empty(self.num_heads, dtype=torch.float32).uniform_(0, 16)
            A_log = torch.log(A)
            self.A_log = nn.Parameter(A_log)
            self.A_log._no_weight_decay = True
            self.D = nn.Parameter(torch.ones(self.num_heads))
            self.D._no_weight_decay = True
            dt_min = 0.001
            dt_max = 0.1
            dt_init_floor = 1e-4
            dt = torch.exp(
                torch.rand(self.num_heads) * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            )
            dt = torch.clamp(dt, min=dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias = nn.Parameter(inv_dt)
            self.dt_bias._no_weight_decay = True

        self.use_residual = use_residual
        if self.use_residual:
            self.D = nn.Parameter(torch.ones(self.num_heads))
            self.D._no_weight_decay = True
        self.use_input_gate = use_input_gate

        # --- Energy-Balanced Selective Memory ---
        self.energy_projection = EnergyProjection(
            num_heads=self.num_heads,
            head_dim=self.head_qk_dim,
            rank=energy_rank,
            energy_threshold=energy_threshold,
            ema_decay=energy_ema_decay,
            recompute_interval=energy_recompute_interval,
            detach_projection=energy_detach_projection,
        )

        self.use_residual_energy_gate = use_residual_energy_gate
        if use_residual_energy_gate:
            self.residual_energy_gate = ResidualEnergyGate(
                num_heads=self.num_heads,
                threshold_init=residual_energy_threshold_init,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Cache]]:
        mode = (
            'fused_recurrent'
            if hidden_states.shape[1] == 1
            else self.mode
        )

        last_state = past_key_values[self.layer_idx] if use_cache else None
        conv_state_q = last_state[0] if use_cache else None
        conv_state_k = last_state[1] if use_cache else None
        conv_state_v = last_state[2] if use_cache else None

        # --- Projections and convolutions (same as GatedDeltaNet) ---
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        q = self.q_conv1d(q, attention_mask, conv_state_q)
        k = self.k_conv1d(k, attention_mask, conv_state_k)
        v = self.v_conv1d(v, attention_mask, conv_state_v)

        # Handle left-padding
        if attention_mask is not None:
            v = v.mul_(attention_mask.unsqueeze(-1))

        # --- Gate (alpha) computation ---
        gk = self.gk_proj(hidden_states).float()
        if self.use_mamba_gate:
            gk = -self.A_log.float().exp() * F.softplus(gk + self.dt_bias)
        else:
            gk = F.logsigmoid(gk) / self.gate_logit_normalizer
        gk = gk.transpose(1, 2)

        # --- Beta computation ---
        beta = self.b_proj(hidden_states).float().sigmoid()
        beta = beta.transpose(1, 2)

        # --- Reshape to (B, H, L, D) ---
        q = rearrange(q, 'b l (h d) -> b h l d', h=self.num_heads)
        if self.num_kv_groups > 1:
            k, v = (
                repeat(
                    x, 'b l (h d) -> b (h g) l d',
                    h=self.num_kv_heads, g=self.num_kv_groups
                )
                for x in (k, v)
            )
        else:
            k, v = (
                rearrange(x, 'b l (h d) -> b h l d', h=self.num_kv_heads)
                for x in (k, v)
            )

        # --- QK normalization ---
        assert self.qk_norm is not None
        if self.qk_norm == 'l2':
            q = l2_norm_fn(q).to(v)
            k = l2_norm_fn(k).to(v)
        elif self.qk_norm == 'softmax':
            k = k.softmax(dim=-1).to(v)
            q = q.softmax(dim=-1).to(v)
        elif self.qk_norm == 'longhorn':
            beta = beta / (1 + beta * (k * k).sum(-1))
        else:
            raise KeyError

        if self.use_input_gate:
            original_v_dtype = v.dtype
            v = (v * (1 - gk.float().exp())[..., None]).to(original_v_dtype)

        # =============================================
        # ENERGY-BALANCED PROJECTION (the key addition)
        # =============================================
        # Project keys and queries into the energy-balanced subspace
        k, q, energy_info = self.energy_projection(k, q)

        # --- Optional: Residual energy gate ---
        if self.use_residual_energy_gate:
            beta = self.residual_energy_gate(v, beta, k)

        # --- Recurrent state ---
        recurrent_state = last_state[-1] if use_cache else None

        if mode == 'chunk':
            o, recurrent_state = chunk_gated_delta_rule(
                q, k, v, beta, gk,
                initial_state=recurrent_state,
                output_final_state=use_cache
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        if past_key_values is not None:
            if self.use_short_conv:
                last_state = (
                    conv_state_q, conv_state_k, conv_state_v, recurrent_state
                )
            else:
                last_state = (recurrent_state,)
            past_key_values.update(last_state, self.layer_idx, q.shape[2])

        if self.use_residual:
            o = o + self.D[None, :, None, None] * v
        o = rearrange(o, 'b h l d -> b l h d')

        g = self.g_proj(hidden_states)
        if self.fuse_norm_and_gate:
            g = rearrange(g, 'b l (h d) -> b l h d', h=self.num_heads)
            o = self.g_norm_swish_gate(o, g)
            o = rearrange(o, 'b l h d -> b l (h d)')
        else:
            o = rearrange(self.g_norm(o), 'b l h d -> b l (h d)')
            o = o * self.gate_fn(g)
        o = self.o_proj(o)

        return o, None, past_key_values

    def get_energy_diagnostics(self) -> dict:
        """Return diagnostic information about the energy-balanced projection."""
        return {
            'eigenvalues': self.energy_projection.cached_eigenvalues,
            'effective_rank': self.energy_projection.cached_rank.item(),
            'ema_initialized': self.energy_projection.ema_initialized.item(),
            'step_count': self.energy_projection.step_counter.item(),
        }

    def init_state(self, batch_size: int) -> Tuple[torch.Tensor]:
        param = next(self.parameters())
        state = tuple()
        state += (
            param.new_zeros(batch_size, self.key_dim, self.conv_size),
            param.new_zeros(batch_size, self.key_dim, self.conv_size),
            param.new_zeros(batch_size, self.value_dim, self.conv_size),
        )
        state += (
            param.new_zeros(
                batch_size, self.num_heads, self.head_qk_dim, self.head_v_dim
            ),
        )
        return state

    def state_size(self, **kwargs) -> int:
        state_size = self.key_dim * self.head_v_dim
        for module in self.children():
            if isinstance(module, ShortConvolution):
                state_size += module.state_size
        return state_size
