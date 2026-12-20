"""V6 producer checks. Stage 131 is issue on MTE2, not a scalar DMA completion."""
from collections import defaultdict

def review(rank):
    d=defaultdict(dict)
    for lane,events in enumerate(rank['lanes']):
        for b,n,k,m in events:
            if k not in (6,8,56,73,75,77,79,80,82,83,85,86,94,98,99,115,130,131,132,133,134,135):
                continue
            if k==99:
                raise ValueError("V6 unexpectedly published a restore relay")
            d[m&255,k,m>>8][lane]=(b,b+n)
    layers=[]
    for l,u in enumerate(rank['active_u'][0]):
        def span(k,c,a=0):return d[l,k,a][c]
        def first(k,a=0):return min(x for x,_ in d[l,k,a].values())
        def last(k,a=0):return max(y for _,y in d[l,k,a].values())
        def require(ok,desc):
            if not ok:raise ValueError(f"r{rank['rank']} layer {l} {desc}")
        writer_end=max(last(115,r) for r in range(48))
        for c in range(32):
            v=32+c*2
            require(span(6,c)[1]<=span(75,c)[0]<=span(130,c)[0]<span(130,c)[1]<=span(56,c,1)[0],
                    f"down weights {c}")
            require(span(56,c,1)[1]<=span(73,c)[0]<span(73,c)[1]<=span(131,c)[0]<span(131,c)[1]
                    <=span(75,c)[1]<=span(77,c)[0],f"FFN, X4, Plan issue {c}")
            require(span(132,v)[1]>=max(writer_end,last(8,96)) and span(132,v)[1]<=span(75,v)[1],
                    f"X4 publication {v}")
            require(span(77,v)[1]<=span(98,v)[0]<span(98,v)[1]<=span(133,v,u)[0]
                    <span(133,v,u)[1]<=span(82,v,u)[1],f"restore staging {v}")
            require(span(79,c,u)[1]<=span(134,c,u)[0]<span(134,c,u)[1]<=span(80,c,u)[1],
                    f"Shared Down lifetime {c}")
            if c<3*u:
                require(span(134,c,u)[1]<=span(135,c,u)[1]<=span(80,c,u)[1],f"first routed panel {c}")
        require(max(t[1] for i,t in d[l,82,u].items() if i>=32 and i%2==0)<=first(85,u),
                "activation write after first W2")
        owner=max(range(32),key=lambda c:span(82,32+2*c,u)[1])
        plan=last(75)
        pieces=[('plan',plan),('entry',span(80,owner,u)[0]),('shared',span(134,owner,u)[1]),
                ('first_job',span(135,owner,u)[1]),('other_jobs',span(80,owner,u)[1]),
                ('nd',span(82,32+2*owner,u)[1]),('join',last(83,u)),('w2_wire',last(86,u))]
        ns={k:b-a for (_,a),(k,b) in zip(pieces,pieces[1:])}
        require(sum(ns.values())==last(86,u)-plan,'endpoint accounting')
        layers.append(dict(layer=l,u=u,owner=owner,ns=ns,
            x4_before_compact_end=sum(span(131,c)[0]<last(8,97) for c in range(32))))
    return dict(rank=rank['rank'],layers=layers,
            totals_us={k:sum(t['ns'][k] for t in layers)/1000 for k in layers[0]['ns']})
