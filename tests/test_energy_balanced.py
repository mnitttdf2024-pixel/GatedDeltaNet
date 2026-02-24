"""
Tests for Energy-Balanced Selective Memory for Gated DeltaNet.

Tests cover:
1. EnergyProjection: covariance computation, balanced energy, rank selection
2. ResidualEnergyGate: gating behavior
3. EnergyBalancedGatedDeltaNet: full forward pass, comparison with baseline
4. Numerical correctness of the projection mathematics
"""

import torch
import torch.nn as nn
import math
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def test_energy_projection_shapes():
    """Test that EnergyProjection produces correct output shapes."""
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection

    B, H, L, D = 2, 4, 128, 64
    proj = EnergyProjection(
        num_heads=H,
        head_dim=D,
        rank=32,
        ema_decay=0.99,
    ).cuda()

    k = torch.randn(B, H, L, D, device='cuda')
    q = torch.randn(B, H, L, D, device='cuda')

    k_proj, q_proj, info = proj(k, q)

    assert k_proj.shape == (B, H, L, D), f"Expected {(B, H, L, D)}, got {k_proj.shape}"
    assert q_proj.shape == (B, H, L, D), f"Expected {(B, H, L, D)}, got {q_proj.shape}"
    assert 'eigenvalues' in info
    assert 'rank' in info
    assert info['rank'] == 32
    print("[PASS] test_energy_projection_shapes")


def test_projection_is_idempotent():
    """Verify that Pi^2 = Pi (projection matrix property)."""
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection

    B, H, L, D = 2, 4, 256, 64
    proj = EnergyProjection(
        num_heads=H,
        head_dim=D,
        rank=32,
        ema_decay=0.0,  # No EMA, use current batch directly
    ).cuda()

    k = torch.randn(B, H, L, D, device='cuda')
    q = torch.randn(B, H, L, D, device='cuda')

    # First pass to initialize
    k_proj1, q_proj1, _ = proj(k, q)

    # Project again - should be the same (Pi^2 = Pi)
    k_proj2, q_proj2, _ = proj(k_proj1, q_proj1)

    err_k = (k_proj1 - k_proj2).abs().max().item()
    err_q = (q_proj1 - q_proj2).abs().max().item()
    assert err_k < 1e-4, f"Projection not idempotent for k: max error {err_k}"
    assert err_q < 1e-4, f"Projection not idempotent for q: max error {err_q}"
    print(f"[PASS] test_projection_is_idempotent (k err: {err_k:.2e}, q err: {err_q:.2e})")


def test_adaptive_rank_selection():
    """Test that adaptive rank selects fewer dimensions for low-rank data."""
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection

    H, D = 4, 64
    B, L = 2, 256

    # Create low-rank data: keys and queries only span a 10-dim subspace
    true_rank = 10
    basis = torch.randn(D, true_rank, device='cuda')
    basis, _ = torch.linalg.qr(basis)  # orthogonalize

    k_coeffs = torch.randn(B, H, L, true_rank, device='cuda')
    q_coeffs = torch.randn(B, H, L, true_rank, device='cuda')
    k = torch.einsum('bhlt,dt->bhld', k_coeffs, basis.T)
    q = torch.einsum('bhlt,dt->bhld', q_coeffs, basis.T)

    proj = EnergyProjection(
        num_heads=H,
        head_dim=D,
        rank=None,  # adaptive
        energy_threshold=0.05,  # keep 95% of energy
        ema_decay=0.0,
    ).cuda()

    _, _, info = proj(k, q)
    selected_rank = info['rank']
    # Adaptive rank should be close to true_rank (within some tolerance)
    assert selected_rank <= true_rank + 5, (
        f"Selected rank {selected_rank} much larger than true rank {true_rank}"
    )
    print(f"[PASS] test_adaptive_rank_selection (true_rank={true_rank}, selected={selected_rank})")


def test_full_rank_is_identity():
    """When rank = d_k, the projection should be identity (no information loss)."""
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection

    B, H, L, D = 2, 4, 128, 64
    proj = EnergyProjection(
        num_heads=H,
        head_dim=D,
        rank=D,  # full rank
        ema_decay=0.0,
    ).cuda()

    k = torch.randn(B, H, L, D, device='cuda')
    q = torch.randn(B, H, L, D, device='cuda')

    k_proj, q_proj, _ = proj(k, q)
    err_k = (k - k_proj).abs().max().item()
    err_q = (q - q_proj).abs().max().item()
    assert err_k < 1e-4, f"Full-rank projection should be identity, k err: {err_k}"
    assert err_q < 1e-4, f"Full-rank projection should be identity, q err: {err_q}"
    print(f"[PASS] test_full_rank_is_identity (k err: {err_k:.2e}, q err: {err_q:.2e})")


def test_balanced_energy_symmetry():
    """Verify B = P^{1/2} Q P^{1/2} is symmetric PSD."""
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection

    H, D = 4, 32
    proj = EnergyProjection(num_heads=H, head_dim=D).cuda()

    # Create random PSD matrices
    A = torch.randn(H, D, D, device='cuda')
    P = torch.bmm(A, A.transpose(-1, -2)) + 0.01 * torch.eye(D, device='cuda')
    B_mat = torch.randn(H, D, D, device='cuda')
    Q = torch.bmm(B_mat, B_mat.transpose(-1, -2)) + 0.01 * torch.eye(D, device='cuda')

    eigenvalues, eigenvectors = proj._compute_balanced_energy(P, Q)

    # All eigenvalues should be non-negative (PSD)
    assert (eigenvalues >= -1e-5).all(), (
        f"Balanced energy should be PSD, min eigenvalue: {eigenvalues.min().item()}"
    )
    # Eigenvalues should be in descending order
    diffs = eigenvalues[:, :-1] - eigenvalues[:, 1:]
    assert (diffs >= -1e-5).all(), "Eigenvalues should be in descending order"
    print("[PASS] test_balanced_energy_symmetry")


def test_residual_energy_gate():
    """Test that ResidualEnergyGate modulates beta correctly."""
    from lit_gpt.energy_balanced_gated_delta_net import ResidualEnergyGate

    B, H, L, D_v, D_k = 2, 4, 128, 64, 64
    gate = ResidualEnergyGate(num_heads=H, threshold_init=0.01).cuda()

    v = torch.randn(B, H, L, D_v, device='cuda')
    beta = torch.ones(B, H, L, device='cuda') * 0.5
    k = torch.randn(B, H, L, D_k, device='cuda')

    beta_gated = gate(v, beta, k)

    # Gated beta should be <= original beta (gate is in [0, 1])
    assert (beta_gated <= beta + 1e-6).all(), "Gated beta should not exceed original"
    # Gated beta should be >= 0
    assert (beta_gated >= -1e-6).all(), "Gated beta should be non-negative"

    # Low energy tokens should have lower beta
    v_low = torch.zeros(B, H, L, D_v, device='cuda')
    beta_gated_low = gate(v_low, beta, k)
    # With zero values, energy is zero, so gate should attenuate
    assert beta_gated_low.mean() < beta_gated.mean(), (
        "Zero-value tokens should have lower gated beta"
    )
    print("[PASS] test_residual_energy_gate")


def test_ema_covariance_tracking():
    """Test that EMA covariances converge to batch statistics over time."""
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection

    H, D = 2, 16
    B, L = 4, 64
    proj = EnergyProjection(
        num_heads=H,
        head_dim=D,
        rank=D,
        ema_decay=0.9,
    ).cuda()
    proj.train()

    # Feed the same distribution multiple times
    torch.manual_seed(42)
    for step in range(50):
        k = torch.randn(B, H, L, D, device='cuda') * 2
        q = torch.randn(B, H, L, D, device='cuda')
        proj(k, q)

    # P_ema should approximate the key covariance (identity * 4 for std=2)
    # Q_ema should approximate the query covariance (identity * 1)
    P_diag = torch.diagonal(proj.P_ema, dim1=-2, dim2=-1)
    Q_diag = torch.diagonal(proj.Q_ema, dim1=-2, dim2=-1)

    # Rough check: P diagonal should be around 4 (var of N(0,2) = 4)
    P_mean_diag = P_diag.mean().item()
    assert 2.0 < P_mean_diag < 8.0, f"P diagonal mean {P_mean_diag} not in expected range"

    # Q diagonal should be around 1
    Q_mean_diag = Q_diag.mean().item()
    assert 0.3 < Q_mean_diag < 3.0, f"Q diagonal mean {Q_mean_diag} not in expected range"
    print(f"[PASS] test_ema_covariance_tracking (P diag mean: {P_mean_diag:.3f}, Q diag mean: {Q_mean_diag:.3f})")


def test_energy_projection_reduces_collision():
    """
    Demonstrate that energy projection reduces memory collision.

    Create keys in a low-rank subspace with some noise directions.
    Show that projected keys have better alignment properties.
    """
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection

    H, D = 1, 64
    B, L = 1, 512
    true_rank = 8

    # Create structured keys in a low-rank subspace + noise
    torch.manual_seed(123)
    basis = torch.randn(D, true_rank, device='cuda')
    basis, _ = torch.linalg.qr(basis)

    k_signal = torch.randn(B, H, L, true_rank, device='cuda') @ basis.T
    k_noise = 0.1 * torch.randn(B, H, L, D, device='cuda')
    k = k_signal + k_noise

    # Queries aligned with the same subspace
    q = torch.randn(B, H, L, true_rank, device='cuda') @ basis.T

    proj = EnergyProjection(
        num_heads=H,
        head_dim=D,
        rank=true_rank,
        ema_decay=0.0,
    ).cuda()

    k_proj, q_proj, info = proj(k, q)

    # Compute k^T q alignment before and after projection
    # Higher alignment = better retrieval
    alignment_before = (k * q).sum(-1).abs().mean().item()
    alignment_after = (k_proj * q_proj).sum(-1).abs().mean().item()

    # Noise norm before vs after
    noise_in_k = (k - k_signal).norm(dim=-1).mean().item()
    noise_in_k_proj = (k_proj - k_signal).norm(dim=-1).mean().item()

    # Projection should reduce noise
    # (though it projects signal too, the noise reduction should be larger)
    print(f"  Noise before projection: {noise_in_k:.4f}")
    print(f"  Noise after projection: {noise_in_k_proj:.4f}")
    print(f"  Alignment before: {alignment_before:.4f}")
    print(f"  Alignment after: {alignment_after:.4f}")
    assert noise_in_k_proj < noise_in_k, "Projection should reduce noise"
    print("[PASS] test_energy_projection_reduces_collision")


def test_recurrent_reference_with_projection():
    """
    Verify energy-balanced projection works with the recurrent reference
    implementation of gated delta rule.
    """
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection
    from lit_gpt.gated_delta_rule_ops.chunk import recurrent_gated_delta_rule_ref

    B, H, L, D_k, D_v = 2, 2, 64, 32, 32
    r = 16

    torch.manual_seed(42)
    q = torch.randn(B, H, L, D_k, device='cuda')
    k = torch.randn(B, H, L, D_k, device='cuda')
    k = torch.nn.functional.normalize(k, dim=-1, p=2)
    q = torch.nn.functional.normalize(q, dim=-1, p=2)
    v = torch.randn(B, H, L, D_v, device='cuda')
    beta = torch.randn(B, H, L, device='cuda').sigmoid()
    g = torch.empty(B, H, L, device='cuda').uniform_(0.01, 0.03).log()

    proj = EnergyProjection(
        num_heads=H,
        head_dim=D_k,
        rank=r,
        ema_decay=0.0,
    ).cuda()

    # Project keys and queries
    k_proj, q_proj, info = proj(k.float(), q.float())

    # Run recurrent reference with projected k, q
    o_proj = recurrent_gated_delta_rule_ref(
        q_proj.float(), k_proj.float(), v.float(), beta.float(), g.float()
    )

    # Run recurrent reference without projection
    o_orig = recurrent_gated_delta_rule_ref(
        q.float(), k.float(), v.float(), beta.float(), g.float()
    )

    # Both should produce valid outputs (finite, reasonable magnitude)
    assert o_proj.isfinite().all(), "Projected output has non-finite values"
    assert o_orig.isfinite().all(), "Original output has non-finite values"

    print(f"  Original output norm: {o_orig.norm().item():.4f}")
    print(f"  Projected output norm: {o_proj.norm().item():.4f}")
    print(f"  Effective rank: {info['rank']}")
    print("[PASS] test_recurrent_reference_with_projection")


def test_eigenvalue_diagnostic():
    """Test that the eigenvalue spectrum provides meaningful diagnostics."""
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection

    H, D = 2, 32
    B, L = 4, 256

    proj = EnergyProjection(
        num_heads=H,
        head_dim=D,
        rank=None,  # adaptive
        energy_threshold=0.1,
        ema_decay=0.0,
    ).cuda()

    # Case 1: Full-rank random data -> large rank
    k1 = torch.randn(B, H, L, D, device='cuda')
    q1 = torch.randn(B, H, L, D, device='cuda')
    _, _, info1 = proj(k1, q1)
    rank_full = info1['rank']

    # Reset
    proj.ema_initialized.fill_(False)
    proj.step_counter.fill_(0)

    # Case 2: Low-rank data -> small rank
    true_r = 4
    basis = torch.randn(D, true_r, device='cuda')
    basis, _ = torch.linalg.qr(basis)
    k2 = torch.randn(B, H, L, true_r, device='cuda') @ basis.T
    q2 = torch.randn(B, H, L, true_r, device='cuda') @ basis.T
    _, _, info2 = proj(k2, q2)
    rank_low = info2['rank']

    assert rank_low < rank_full, (
        f"Low-rank data should give smaller rank: got {rank_low} vs {rank_full}"
    )
    print(f"[PASS] test_eigenvalue_diagnostic (full_rank_data: r={rank_full}, low_rank_data: r={rank_low})")


def test_gradient_flow():
    """Verify gradients flow through the energy-balanced layer."""
    from lit_gpt.energy_balanced_gated_delta_net import EnergyProjection
    from lit_gpt.gated_delta_rule_ops.chunk import chunk_gated_delta_rule

    B, H, L, D_k, D_v = 2, 2, 128, 64, 64
    dtype = torch.bfloat16

    q = torch.randn(B, H, L, D_k, device='cuda', dtype=dtype, requires_grad=True)
    k = torch.randn(B, H, L, D_k, device='cuda', dtype=dtype)
    k = torch.nn.functional.normalize(k, dim=-1, p=2).requires_grad_(True)
    q_norm = torch.nn.functional.normalize(q, dim=-1, p=2)

    v = torch.randn(B, H, L, D_v, device='cuda', dtype=dtype, requires_grad=True)
    beta = torch.randn(B, H, L, device='cuda').sigmoid()
    g = torch.empty(B, H, L, device='cuda').uniform_(0.01, 0.03).log()
    beta.requires_grad_(True)
    g.requires_grad_(True)

    proj = EnergyProjection(
        num_heads=H,
        head_dim=D_k,
        rank=32,
        detach_projection=True,
    ).cuda()

    k_proj, q_proj, _ = proj(k, q_norm)

    o, _ = chunk_gated_delta_rule(q_proj, k_proj, v, beta, g, BT=64)
    loss = o.sum()
    loss.backward()

    # Gradients should flow to q, k, v, beta, g
    assert q.grad is not None, "No gradient for q"
    assert k.grad is not None, "No gradient for k"
    assert v.grad is not None, "No gradient for v"
    assert beta.grad is not None, "No gradient for beta"
    assert g.grad is not None, "No gradient for g"

    # Gradients should be finite
    assert q.grad.isfinite().all(), "Non-finite gradient for q"
    assert k.grad.isfinite().all(), "Non-finite gradient for k"
    assert v.grad.isfinite().all(), "Non-finite gradient for v"
    print("[PASS] test_gradient_flow")


if __name__ == '__main__':
    torch.manual_seed(42)

    print("=" * 60)
    print("Energy-Balanced Selective Memory Tests")
    print("=" * 60)

    tests = [
        test_energy_projection_shapes,
        test_projection_is_idempotent,
        test_adaptive_rank_selection,
        test_full_rank_is_identity,
        test_balanced_energy_symmetry,
        test_residual_energy_gate,
        test_ema_covariance_tracking,
        test_energy_projection_reduces_collision,
        test_recurrent_reference_with_projection,
        test_eigenvalue_diagnostic,
        test_gradient_flow,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"[FAIL] {test.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print("=" * 60)
