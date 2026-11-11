"""
Milestone 1: numpy reference implementation of FlashAttention.

All tensors use [batch, heads, sequence, head_dim] layout. The project defaults
are heads=8 and head_dim=32. L uses natural logarithms and has shape [B, H, T].
Attention dropout is disabled. Inputs are not modified.
"""

import numpy as np


def dense_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = True,
    scale: float | None = None,  # should be 1/sqrt(D) if None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Naive dense attention forward, O = softmax(Q @ K.T) @ V, L = logsumexp(Q @ K.T).
    Return (O, L) using full attention matrices as a correctness oracle.

    Q, K, V: float32 arrays with identical shape [B, H, T, D].
    O: [B, H, T, D]; L: [B, H, T]. Default scale is 1/sqrt(D).
    """
    B, H, T, D = q.shape
    if scale is None:
        # Python float, not np.float64: under NumPy 2 an np.float64 scalar
        # would silently promote float32 inputs to float64 outputs.
        scale = float(1.0 / np.sqrt(D))
    # print(f"k.shape: {k.shape}, q.shape: {q.shape}, v.shape: {v.shape}, scale: {scale}")
    S = (q @ k.transpose(0, 1, 3, 2)) * scale
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        S = np.where(mask, -np.inf, S)
    S_max = np.max(S, axis=-1, keepdims=True)
    S_shifted = S - S_max
    P = np.exp(S_shifted)
    P_sum = np.sum(P, axis=-1, keepdims=True)
    P = P / P_sum
    O = P @ v
    L = S_max.squeeze(-1) + np.log(P_sum.squeeze(-1))
    return O, L


def dense_backward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    o: np.ndarray,
    do: np.ndarray,
    lse: np.ndarray,
    *,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Naive implementation of attention backward

    Return (dQ, dK, dV), each matching its corresponding input shape.

    O and L must come from forward with the same inputs, scale and causal flag.
    dO is the upstream gradient, with the same shape as O.
    """
    _, _, T, D = q.shape
    if scale is None:
        scale = float(1.0 / np.sqrt(D))
    # print(f"k.shape: {k.shape}, q.shape: {q.shape}, v.shape: {v.shape}, scale: {scale}")
    S = q @ k.transpose(0, 1, 3, 2) * scale
    # Recompute masked scores and P = exp(S - L[..., None]).
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        S = np.where(mask, -np.inf, S)
    P = np.exp(S - lse[..., None])
    # Compute dV = P.T @ dO and dP = dO @ V.T.
    dV = P.swapaxes(-2, -1) @ do
    dP = do @ v.swapaxes(-2, -1)
    # Compute delta = sum(dO * O, axis=-1, keepdims=True)  (== rowsum(dP * P)).
    delta = np.sum(do * o, axis=-1, keepdims=True)
    # Compute dS = P * (dP - delta).
    dS = P * (dP - delta)
    # Return scale * (dS @ K), scale * (dS.T @ Q), dV.
    dQ = scale * (dS @ k)
    dK = scale * (dS.swapaxes(-2, -1) @ q)
    return dQ, dK, dV


def attention_query_tile(Q_blk, K, V, kv_bsize, *, q_start, scale=None, causal=True):
    """
    compute a single query tile with online softmax, returning the output and
    the logsumexp for each row of the tile. This is a helper function for tiled_forward.
    """
    Q_bsize, D = Q_blk.shape
    if scale is None:
        scale = float(1.0 / np.sqrt(D))
    if causal:
        q_positions = q_start + np.arange(Q_bsize)
    T, _ = K.shape
    m = np.full(Q_bsize, -np.inf, dtype=Q_blk.dtype)
    l = np.zeros(Q_bsize, dtype=Q_blk.dtype)
    u = np.zeros((Q_bsize, D), dtype=V.dtype)

    kv_end = min(T, q_start + Q_bsize) if causal else T

    for start in range(0, kv_end, kv_bsize):
        K_blk = K[start : start + kv_bsize, :]
        V_blk = V[start : start + kv_bsize, :]
        # print(f"K_blk.shape: {K_blk.shape}, V_blk.shape: {V_blk.shape}")
        S_blk = (Q_blk @ K_blk.T) * scale
        if causal:
            k_positions = start + np.arange(K_blk.shape[0])

            mask = k_positions[None, :] > q_positions[:, None]
            S_blk = np.where(mask, -np.inf, S_blk)

        m_blk = np.max(S_blk, axis=1)
        m_new = np.maximum(m, m_blk)
        alpha = np.exp(m - m_new)
        weights = np.exp(S_blk - m_new[:, None])
        u = alpha[:, None] * u + weights @ V_blk
        l = alpha * l + np.sum(weights, axis=1)
        m = m_new
    O_blk = u / l[:, None]
    L_blk = m + np.log(l)  # (Q_bsize,)
    return O_blk, L_blk


def tiled_forward(
    q,
    k,
    v,
    *,
    block_q=32,
    block_k=32,
    causal=True,
    scale=None,
):
    B, H, T, D = q.shape

    if scale is None:
        scale = float(1.0 / np.sqrt(D))

    O = np.empty_like(q)
    L = np.empty((B, H, T), dtype=q.dtype)

    for b in range(B):
        for h in range(H):
            # now each q, k, v is [T, D], where T is the sequence length and D is the head dimension
            for q_start in range(0, T, block_q):
                q_end = min(q_start + block_q, T)

                Q_blk = q[b, h, q_start:q_end, :]

                # Pass the full K/V sequence
                O_blk, L_blk = attention_query_tile(
                    Q_blk, k[b, h], v[b, h], block_k, q_start=q_start, scale=scale, causal=causal
                )

                O[b, h, q_start:q_end, :] = O_blk
                L[b, h, q_start:q_end] = L_blk

    return O, L


def attention_kv_tile_backward(
    K_blk,
    V_blk,  # [Bk, D]  the current tile
    Q,
    dO,
    lse,
    delta,  # [T, D], [T, D], [T], [T, 1]
    dQ,  # [T, D]
    block_q,
    *,
    k_start,
    scale,
    causal,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (dK_blk, dV_blk) for one K/V tile; accumulate into dQ in place."""
    K_bsize, D = K_blk.shape
    dK, dV = np.zeros_like(K_blk), np.zeros_like(V_blk)
    if scale is None:
        scale = float(1.0 / np.sqrt(D))
    if causal:
        k_positions = k_start + np.arange(K_bsize)
    T = Q.shape[0]
    # Inner loop covers every query row of the sequence, not just K_bsize rows.
    for q_start in range(0, T, block_q):
        # Skip query tiles that lie entirely before this K tile (all masked).
        # Using the unclamped end is conservative for a partial last tile.
        if causal and q_start + block_q - 1 < k_start:
            continue
        Q_blk = Q[q_start : q_start + block_q]
        dO_blk = dO[q_start : q_start + block_q]
        S_blk = scale * (Q_blk @ K_blk.T)
        if causal:
            q_positions = q_start + np.arange(Q_blk.shape[0])
            mask = k_positions[None, :] > q_positions[:, None]
            S_blk = np.where(mask, -np.inf, S_blk)

        P_blk = np.exp(S_blk - lse[q_start : q_start + block_q, None])
        dV += P_blk.T @ dO_blk
        dP = dO_blk @ V_blk.T

        dS_blk = P_blk * (dP - delta[q_start : q_start + block_q])
        dQ[q_start : q_start + block_q] += scale * (dS_blk @ K_blk)
        dK += scale * (dS_blk.T @ Q_blk)
    return dK, dV


def tiled_backward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    o: np.ndarray,
    do: np.ndarray,
    lse: np.ndarray,
    *,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (dQ, dK, dV) using probability recomputation per tile.

    Use an outer K/V loop and inner Q loop to model the proposed CUDA schedule.
    NumPy runs sequentially; its += operations do not model CUDA synchronization.
    """
    B, H, T, D = q.shape
    dQ, dK, dV = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    delta = np.sum(do * o, axis=-1, keepdims=True)
    for b in range(B):
        for h in range(H):
            for k_start in range(0, T, block_k):
                k_end = min(k_start + block_k, T)
                dK_blk, dV_blk = attention_kv_tile_backward(
                    k[b, h, k_start:k_end],
                    v[b, h, k_start:k_end],
                    q[b, h],
                    do[b, h],
                    lse[b, h],
                    delta[b, h],
                    dQ[b, h],
                    block_q,
                    k_start=k_start,
                    scale=scale,
                    causal=causal,
                )
                dK[b, h, k_start:k_end] = dK_blk
                dV[b, h, k_start:k_end] = dV_blk
    return dQ, dK, dV


if __name__ == "__main__":
    # Quick sanity check of the forward pass.
    B, H, T, D = 2, 3, 8, 8

    # Generate random inputs and compare dense vs tiled implementations.
    q = np.random.randn(B, H, T, D).astype(np.float32)
    k = np.random.randn(B, H, T, D).astype(np.float32)
    v = np.random.randn(B, H, T, D).astype(np.float32)

    # Test forward pass
    o1, l1 = dense_forward(q, k, v, causal=True, scale=1.0 / np.sqrt(D))
    o2, l2 = tiled_forward(q, k, v, block_q=2, block_k=2, causal=True, scale=1.0 / np.sqrt(D))

    print("O max diff:", np.max(np.abs(o1 - o2)))
    print("L max diff:", np.max(np.abs(l1 - l2)))
    print("NaN in O:", np.isnan(o2).any())

    np.testing.assert_allclose(o1, o2, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(l1, l2, rtol=1e-4, atol=1e-5)

    # Test backward pass
    do = np.random.randn(B, H, T, D).astype(np.float32)
    dQ1, dK1, dV1 = dense_backward(q, k, v, o1, do, l1)
    # Unequal, non-dividing tile sizes so multiple and partial tiles are exercised.
    dQ2, dK2, dV2 = tiled_backward(q, k, v, o2, do, l2, block_q=2, block_k=3)
    print("dQ max diff:", np.max(np.abs(dQ1 - dQ2)))
    print("dK max diff:", np.max(np.abs(dK1 - dK2)))
    print("dV max diff:", np.max(np.abs(dV1 - dV2)))
    np.testing.assert_allclose(dQ1, dQ2, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dK1, dK2, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dV1, dV2, rtol=1e-4, atol=1e-5)
    print("All tests passed!")
