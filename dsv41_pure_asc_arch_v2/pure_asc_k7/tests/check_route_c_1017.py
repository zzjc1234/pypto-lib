"""Compare base and prefetched Gate/Shared panel assembly on real 1017 weights."""
import argparse
import json
from pathlib import Path

import numpy as np

K, N, EXPERTS, ROWS = 5120, 288, 384, 8
PANEL_K, WIDTH, LAYERS, RANKS = 1024, 32, 40, 8


def bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def bf16_bits(values):
    bits = values.astype(np.float32, copy=False).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def fp8(words):
    exponent = (words >> 3) & 15
    mantissa = (words & 7).astype(np.float32)
    sign = np.where(words & 128, np.float32(-1), np.float32(1))
    return sign * np.ldexp(np.where(exponent == 0, mantissa / 8, 1 + mantissa / 8),
                          np.maximum(exponent, 1).astype(np.int16) - 7)


def load(archive, name, dtype, shape):
    return np.memmap(archive / f"{name}.bin", mode="r", dtype=dtype, shape=shape)


def dot(x, tile):
    # Match the ten K512 issue boundaries in both device schedules.
    acc = None
    for begin in range(0, K, 512):
        partial = x[:, begin:begin + 512] @ tile[begin:begin + 512]
        acc = partial if acc is None else acc + partial
    return acc


def compare_gate(x, weight, offsets):
    slab = np.empty(512 * 1024, dtype=np.uint8)
    assembled = np.empty_like(weight)
    for col in range(0, EXPERTS, WIDTH):
        for panel, offset in enumerate(offsets):
            k = panel * PANEL_K
            block = weight[col:col + WIDTH, k:k + PANEL_K].copy()
            slab[offset:offset + block.nbytes] = block.view(np.uint8).ravel()
        for panel, offset in enumerate(offsets):
            k = panel * PANEL_K
            size = WIDTH * PANEL_K * 2
            assembled[col:col + WIDTH, k:k + PANEL_K] = slab[offset:offset + size].view("<u2").reshape(WIDTH, PANEL_K)
    np.testing.assert_array_equal(assembled, weight)
    reference = dot(x, np.ascontiguousarray(bf16(weight).T))
    staged = dot(x, np.ascontiguousarray(bf16(assembled).T))
    np.testing.assert_array_equal(staged.view(np.uint32), reference.view(np.uint32))


def compare_shared(x, weights, scales, base):
    # The 1017 NZ bank stores one N32 payload panel in a contiguous K*N32 span.
    # The MX_B_NN scale load sees two N16 spans with the full-bank K pitch.
    slab = np.empty(512 * 1024, dtype=np.uint8)
    staged_w = np.empty_like(weights)
    staged_s = np.empty_like(scales)
    panel_bytes = PANEL_K * WIDTH
    scale_span = PANEL_K // 32 * 16
    for col in range(0, N, WIDTH):
        for panel in range(K // PANEL_K):
            start = base + panel * (panel_bytes + scale_span * 2)
            src = col * K + panel * panel_bytes
            slab[start:start + panel_bytes] = weights[src:src + panel_bytes]
            for half in range(2):
                src_scale = (col + half * 16) * (K // 32) + panel * scale_span
                offset = start + panel_bytes + half * scale_span
                slab[offset:offset + scale_span] = scales[src_scale:src_scale + scale_span]
        for panel in range(K // PANEL_K):
            start = base + panel * (panel_bytes + scale_span * 2)
            src = col * K + panel * panel_bytes
            staged_w[src:src + panel_bytes] = slab[start:start + panel_bytes]
            for half in range(2):
                src_scale = (col + half * 16) * (K // 32) + panel * scale_span
                offset = start + panel_bytes + half * scale_span
                staged_s[src_scale:src_scale + scale_span] = slab[offset:offset + scale_span]

    np.testing.assert_array_equal(staged_w, weights)
    np.testing.assert_array_equal(staged_s, scales)
    def dequant(payload, exponents):
        physical = fp8(payload.reshape(N // WIDTH, K, WIDTH)).transpose(1, 0, 2).reshape(K, N)
        codes = exponents.reshape(N // 16, K // 32, 16).transpose(1, 0, 2).reshape(K // 32, N)
        return np.ascontiguousarray(np.ldexp(physical, np.repeat(codes.astype(np.int16) - 127, 32, axis=0)))
    reference = dot(x, dequant(weights, scales))
    staged = dot(x, dequant(staged_w, staged_s))
    np.testing.assert_array_equal(staged.view(np.uint32), reference.view(np.uint32))
    np.testing.assert_array_equal(bf16_bits(staged), bf16_bits(reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("seed", type=Path)
    parser.add_argument("layout", type=Path)
    args = parser.parse_args()
    archive = args.weights
    tokens = json.loads(args.seed.read_text())["proposals"]
    layout = json.loads(args.layout.read_text())
    assert len(tokens) == ROWS

    embed = load(archive, "target_embedding_weight", "<u2", (RANKS, 16160, K))
    gate = load(archive, "gate_weight", "<u2", (RANKS, LAYERS, EXPERTS, K))
    norm = load(archive, "ffn_norm_weight", "<u2", (RANKS, LAYERS, K))
    shared = [(load(archive, f"shared_w{branch}", "u1", (RANKS, LAYERS, K * N)),
               load(archive, f"shared_w{branch}_scale", "u1", (RANKS, LAYERS, K * N // 32))) for branch in (1, 3)]
    input_rows = np.stack([bf16(embed[token // 16160, token % 16160]) for token in tokens])
    for rank in range(RANKS):
        for layer in (0, 14, 39):
            x = bf16(bf16_bits(input_rows * bf16(norm[rank, layer])))
            compare_gate(x, gate[rank, layer], layout["gate_l1"])
            for payload, scale in shared:
                compare_shared(x, payload[rank, layer], scale[rank, layer], layout["shared_l1"])
    print(json.dumps({"ranks": RANKS, "model": 1017, "layers": [0, 14, 39],
                      "real_agentx_seed_ids": tokens, "gate_fp32_exact": RANKS * 3 * ROWS * EXPERTS,
                      "shared_fp32_and_bf16_exact": RANKS * 3 * 2 * ROWS * N}, indent=2))


if __name__ == "__main__":
    main()
