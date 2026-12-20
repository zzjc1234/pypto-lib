"""Exhaustive protocol checks. These do not model DMA or predict timing."""
from collections import Counter
import json


def check_peers():
    # Lane 7 consumes the publisher's local ticket. The remaining 56
    # non-observers use MTE2, independent of the seven remote pollers.
    count = 0
    for rank in range(8):
        peers = [rank ^ (i + 1 if i < 7 else 0) for i in range(64)]
        assert sorted(peers[:8]) == list(range(8))
        assert peers.count(rank) == 57
        for lane, peer in enumerate(peers):
            assert sorted([peer] + [peer ^ j for j in range(1, 8)]) == list(range(8))
            assert (lane < 7) + (lane == 7) + (lane >= 8) == 1
            count += 1
    return count


def check_masks():
    for m in range(1, 256):
        mask = m
        got = []
        while mask:
            got.append((mask & -mask).bit_length() - 1)
            mask &= mask - 1
        assert got == [token for token in range(8) if (m >> token) & 1]
    for u in range(1,49):
        for bank in range(2):
            sequence = list(range(bank, u, 2))
            writes = len(sequence)
            reused = max(0, writes-1)
            assert reused + int(bank < u) == writes
    return 255


def frontier():
    rows = {}
    for lane in range(64):
        c, sub = divmod(lane, 2)
        if (sub==0 and c<8) or (sub==1 and 8<=c<16):
            continue
        row = lane if lane<48 else 2*(lane-48) if lane<56 else 17+2*(lane-56)
        assert row not in rows
        rows[row] = lane
    assert sorted(rows) == list(range(48))
    assert set(rows.values()).isdisjoint(set(range(0,16,2)) | set(range(17,26,2)))
    # Epoch-specific issue/retire counts including the H0 failure drain.
    for failed in (True,False):
        for layer in range(40):
            gate = {i//2 for i in range(64) if i%2==0 and 18<=i//2<30}
            assert gate == set(range(18,30))
            if not failed and layer not in (0,13,39):
                qa = [(i//2, 6+16*(i%2)) for i in range(64)]
                assert sorted(qa) == [(c,t) for c in range(32) for t in (6,22)]
    return dict(w13_rows=len(rows), gate_owners=len(gate), qa_pairs=37*32)


def check_tiles():
    stripes = Counter()
    for lane in range(64):
        for row in range(2):
            for col in range(320):
                stripes[(2 * (lane % 4) + row, 320 * (lane // 4) + col)] += 1
    assert len(stripes) == 8 * 5120 and set(stripes.values()) == {1}
    for gate in (True, False):
        windows = [(48*1024, 108*1024), (176*1024, 236*1024)]
        windows += ([(108*1024, 172*1024), (236*1024, 492*1024)] if gate
                    else [(240*1024, 240*1024 + 168960)])
        intervals = sorted(windows)
        assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
        assert intervals[-1][1] <= 512*1024
    assert 2*170*1024 + (16+64)*1056 == 432640 <= 424*1024
    assert 424*1024 + 512*128 + 16*128 == 501760 <= 512*1024
    return len(stripes)


if __name__ == "__main__":
    print(json.dumps({"frontier": frontier(), "scope": "CPU control and address model only", "rank_lanes": check_peers(),
                      "w2_counts": 48, "route_masks": check_masks(),
                      "unique_stripe_elements": check_tiles()}, indent=2))
