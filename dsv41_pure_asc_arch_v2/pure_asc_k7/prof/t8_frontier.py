"""Non-overlapping, same-device timings for the 40-layer one-hop path."""
from collections import defaultdict
from statistics import mean, median
from struct import iter_unpack


def counters(root):
    by_role = {42: [], 106: []}
    for f in sorted(root.glob("PipeUtilization/*/device_*/data/ffts_profile*.slice_0")):
        for values in iter_unpack("<16Q", f.read_bytes()):
            tag = values[0] & 127
            if tag in by_role:
                by_role[tag].append(dict(total=values[1], scalar=values[6],
                                         access=values[10], miss=values[11]))
    if any(len(v) != 8 for v in by_role.values()):
        raise ValueError("incomplete PMU counters")
    return {name: {"devices": rows, "median": {k: median(x[k] for x in rows) for k in rows[0]}}
            for name,rows in zip(("AIC","AIV"),by_role.values())}


def ledger(rank):
    t = defaultdict(list)
    for lane, records in enumerate(rank["lanes"]):
        for start, duration, event, meta in records:
            layer, aux = meta & 255, meta >> 8
            if layer < 40:
                t[layer,event,aux].append((start,start+duration,lane))

    total = defaultdict(int)
    detail = []
    for layer,u in enumerate(rank["active_u"][0]):
        def first(event, aux=0):
            return min(x[0] for x in t[layer,event,aux])
        def last(event, aux=0):
            return max(x[1] for x in t[layer,event,aux])
        # Bound each transition by its producer. Gate can overlap FP8,
        # and the Shared projection can overlap both Gate and Top6.
        last_write = max(last(8,97), last(76), last(73))
        fp8 = last(94,0)
        gate = first(74)
        ob = last(5,100)
        ready = last(28)
        admit = last(45)
        post = last(46)
        chain = [("ob",ob), ("publish",ready), ("admit",admit), ("pull_post",post),
                 ("to_first_gate",gate), ("gate",last(74)), ("gate_to_top6",first(8,96)),
                 ("top6",last(8,96)), ("compact_admission",first(8,97)),
                 ("compact",last(8,97)), ("late_write",last_write), ("plan_exit",last(75))]
        vals = {k:y-x for (_,x),(k,y) in zip(chain,chain[1:])}
        if any(v<0 for v in vals.values()) or sum(vals.values()) != last(75)-ob:
            raise ValueError(f"invalid critical path on rank {rank['rank']} L{layer}")
        vals.update(ob_to_plan=last(75)-ob, h0_before_ob=ob-first(6),
                    shared_only=max(0,last(76)-max(last(73),last(8,97))),
                    hc_only=max(0,last(73)-max(last(76),last(8,97))),
                    gate_headstart=max(0,fp8-gate), post_to_norm=last(46,1)-post,
                    norm_to_release=fp8-last(46,1), plan_to_w2=last(85,u)-last(75),
                    gate_internal_max=max(b-a for a,b,_ in t[layer,74,0]),
                    shared_wait_and_activation=last(76)-first(76),
                    sync_top6_to_compact=first(8,97)-last(8,96))
        # Attribute #77 movement explicitly. Never compare two independent
        # rank clocks. Track both the last AIV0 and the first C0 launch.
        late = max((p for p in t[layer,82,u] if p[2]>=32 and p[2]%2==0),key=lambda x:x[1])
        c = (late[2]-32)//2
        producer, = (p for p in t[layer,80,u] if p[2]==c)
        def c0(event):
            item, = (p for p in t[layer,event,0] if p[2]==0)
            return item[0]
        vals.update(c0_h0=c0(77)-c0(6),c0_moe=c0(11)-c0(77),
                    front_offset=ob-c0(6),handoff_offset=c0(77)-last(75),
                    wire_offset=c0(11)-last(86,u),plan_to_wire=last(86,u)-last(75),
                    ob_to_wire=last(86,u)-ob,plan_to_ready=last(83,u)-last(75),
                    ready_to_wire=last(86,u)-last(83,u),
                    late_start=producer[0]-last(75),late_cube=producer[1]-producer[0],
                    late_vector=late[1]-producer[1],release83=last(83,u)-late[1])
        if (vals['front_offset']+vals['ob_to_plan']+vals['handoff_offset']!=vals['c0_h0'] or
                vals['plan_to_wire']-vals['handoff_offset']+vals['wire_offset']!=vals['c0_moe'] or
                sum(vals[k] for k in ('late_start','late_cube','late_vector','release83'))!=vals['plan_to_ready']):
            raise ValueError(f"MoE cut mismatch rank {rank['rank']} layer {layer}")
        if layer < 39:
            next2 = max(x[1] for x in t[layer+1,2,0])
            vals.update(w2_to_next=next2-last(85,u))
            if layer not in (0,13):
                qa = max(x[1] for x in t[layer+1,91,145])
                vals.update(w2_to_qa=qa-last(85,u))
        for key,value in vals.items():
            total[key] += value
        detail.append(dict(layer=layer, **vals))
    total["boundaries"] = total["ob_to_plan"] + total["w2_to_next"]
    return dict(rank=rank["rank"], sum_us={k:v/1000 for k,v in total.items()}, layers_ns=detail)


def report(root,ranks):
    rows = [ledger(r) for r in ranks]
    metrics = {k:median(v["sum_us"][k] for v in rows) for k in rows[0]["sum_us"]}
    means = {k:mean(r["sum_us"][k] for r in rows) for k in metrics}
    return dict(per_rank=rows, median_us=metrics, mean_us=means, pmu=counters(root))
