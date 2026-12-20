#!/usr/bin/env python3
"""Check Astra A1/A2 against the Slot 249 trace and 1017 first-step gates."""
import argparse
from collections import Counter
import json
from pathlib import Path

from review_mla_wave2 import EVENT, review


def audit_rings(path, meta, a2):
    stride = meta["trace_cap_per_core"] * EVENT.size
    ranks = []
    for rank in range(8):
        report = {"rank":rank,"missing":[],"sparse_pair_qk":0,"sparse_pair_pv":0,"merge_scale_writers":0}
        ring = memoryview((path/"mode-b"/f"rank{rank}"/"trace.bin").read_bytes())
        for lane in range(96):
            counts = Counter()
            for tick, elapsed, stage, aux in EVENT.iter_unpack(ring[lane*stride:(lane+1)*stride]):
                if not tick or not elapsed:
                    continue
                if stage == 1:
                    break
                counts[stage,aux&255,aux>>8] += 1
            cluster = lane if lane < 32 else (lane-32)//2
            for layer in range(40):
                lease_lanes = meta.get("onehop_lease_lanes", 0)
                if meta.get("target_hc_ring_slots") == 80:
                    prefetched = meta.get("t8_prime_clusters") == 32 or cluster >= 8
                else:
                    prefetched = cluster >= lease_lanes if lease_lanes else cluster < 28
                expected = 0x65 if layer not in (0, 1, 14) and prefetched else 0x60
                paths = [code for stage,lid,code in counts if stage==3 and lid==layer]
                if paths != [expected] or counts[3,layer,expected]!=1:
                    report["missing"].append({"lane":lane,"layer":layer,"front_paths":paths,"expected":expected})
                if not a2:
                    continue
                for phase,field in ((0x6c,"sparse_pair_qk"),(0x6d,"sparse_pair_pv")):
                    count=counts[4,layer,phase]
                    report[field]+=count
                    if count!=(2 if lane<32 and layer>=2 else 0):
                        report["missing"].append({"lane":lane,"layer":layer,"phase":field,"actual":count})
                count=counts[5,layer,0x6e]
                report["merge_scale_writers"]+=count
                if count!=(1 if lane>=32 else 0):
                    report["missing"].append({"lane":lane,"layer":layer,"phase":"merge_scale","actual":count})
        ranks.append(report)
    return ranks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agentx",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--a2",action="store_true")
    args=parser.parse_args()
    result=review(args.agentx,baseline=True)
    result["a2"]=args.a2
    result["hits"]=audit_rings(args.agentx,result["diagnostic"],args.a2)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    error_count=sum(len(record["missing"]) for record in result["hits"])
    print(f"Astra MLA first-step pass={result['first_step_prefix_match']}, coverage errors={error_count}")
    if error_count or not result["first_step_prefix_match"]:
        raise SystemExit("Astra MLA prefix or coverage did not pass; raw evidence preserved")


if __name__=="__main__":
    main()
