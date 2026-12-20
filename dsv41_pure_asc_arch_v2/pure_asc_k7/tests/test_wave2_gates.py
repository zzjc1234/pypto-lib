"""Validate the archive checker using real captures and in-memory schema cases only."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"prof"))
from review_t8 import check_receipts, golden, decode_ranks, summarize, lane_receipts
from review_hc_async import review_rank
from review_mega_v8r1 import review_rank as review_graph
from review_source_e2e import report
from track6_cut350 import check


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("missing expected rejection")


def test(results):
    def capture(slot):
        return next(results.glob(f"slot_{slot}_*/agentx"))
    ref = golden(capture(477))
    assert check_receipts(capture(482),ref)["sum_u_delta"] == [0,47,147,44,0,0]
    rejects(lambda:check_receipts(capture(495),ref))
    cap = capture(493)
    assert check_receipts(cap,ref)["sum_u_delta"] == [0]*6
    meta = json.loads((cap/"diagnostic-result.json").read_text())
    ranks = decode_ranks(cap/"mode-b",8,meta["trace_cap_per_core"],target_hc_ring=True)
    assert len(check(cap,ranks)["coverage"]) == 8 and report(cap,ranks)["coverage_pass"]
    for rank in ranks:
        rank["target_hc_async_r1"] = True
        review_rank(rank)
        review_graph(rank,False,True)
        rejects(lambda:lane_receipts(0,rank["lanes"][0],rank["active_u"][0],rank["rank"]))
        # Add schema-only records in memory to exercise count, role and
        # time checks. Never write these records to an experiment archive.
        for lane, records in enumerate(rank["lanes"]):
            extra = []
            for b,d,s,m in records:
                l,a = m&255,m>>8
                def emit(tag,aux,tick=b):
                    extra.append((tick,1,tag,l+(aux<<8)))
                if s == 2:
                    emit(102, int(l>0))
                if s == 75:
                    emit(101,2)
                if s == 18:
                    emit(101,3)
                if s == 85 and l not in (0,13,39):
                    emit(105,1)
                if s == 45 and a < 2:
                    emit(103, a*128+(rank["rank"]^(lane-31 if lane<39 else 0)))
                if s == 67:
                    emit(104,a)
                if s == 96:
                    for slot in range(a):
                        emit(106,slot)
            records.extend(extra)
            counts = rank["active_u"][0]
            rejects(lambda:lane_receipts(lane,records[:-1],counts,rank["rank"]))
            rejects(lambda:lane_receipts(lane,records+extra[-1:],counts,rank["rank"]))
    result = summarize(ranks)
    assert result["early_issues"] == 40960
    return dict(scope="unit checks only", lanes=768, bad_receipts_495_rejected=True,
                baseline_493_accepted=True, missing_and_duplicate_rejected=True)


if __name__ == "__main__":
    print(json.dumps(test(Path(sys.argv[1])),indent=2))
