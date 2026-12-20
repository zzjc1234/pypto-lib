"""Inspect W2 final-read, reuse, carry and Engram edges in the linked images."""
import hashlib
import json
from pathlib import Path
import re
import sys

from check_device import device_images, sections
from check_target_hc640_device import edges


def audit(root, mode):
    lib = root / f"libdsv41_k7_mode{mode}.so"
    image, = device_images(lib)
    elf = root / f"mode{mode}-image0.elf"
    assert image == elf.read_bytes()
    _, _, sec, _ = sections(image)
    table, calls = edges('/usr/local/Ascend/cann-9.3.0/bin/llvm-objdump', elf)
    asm = elf.with_suffix('.sass').read_text()
    syms = {int(pc,16):body for pc,name,body in re.findall(
        r'^([0-9a-f]+) <([^>]+)>:\n(.*?)(?=^\w+ <|\Z)', asm, re.M|re.S)}
    def find(part, role="cube"):
        matches = [pc for pc, (_, name) in table.items() if part in name and name.endswith('.'+role)]
        assert len(matches) == 1, (part, role, matches)
        return matches[0]
    def call(origin, dest):
        points = [pc for pc,k in calls[origin] if k == dest]
        assert len(points)==1, points
        return points[0]
    def pcs(addr, op):
        return [int(pc,16) for pc in re.findall(r"^\s*([0-9a-f]+):\s+\w+\s+"+op+r"\b", syms[addr], re.M)]
    def last(addr, op):
        return max(pcs(addr,op))
    route = find('run_route_cE')
    prime = find('prime_after_w2')
    dispatch = find('run_target_dispatchI')
    order = {
        "MTE1_release":last(route,r'SET_FLAGI.MTE1.MTE2\s+#6'),
        "MTE2_acquire":last(route,r'WAIT_FLAGI.MTE1.MTE2\s+#6'),
        "next_qa_kv_qb_issue":call(route,prime),
        "bank0_free":last(route,r'WAIT_INTRA_BLOCKI.F\s+#7'),
        "bank1_free":last(route,r'WAIT_INTRA_BLOCKI.F\s+#9'),
        "M_release":last(route,r'SET_FLAGI.M.MTE1\s+#6'),
        "MTE1_acquire":last(route,r'WAIT_FLAGI.M.MTE1\s+#6'),
        "FIX_release":last(route,r'SET_FLAGI.F.M\s+#6'),
        "M_acquire":last(route,r'WAIT_FLAGI.F.M\s+#6')}
    assert list(order.values()) == sorted(order.values()), order
    assert not re.search(r'\b(MMAD|MOV_L0|MOV_ACC|BAR.ALL)', syms[prime])
    assert call(dispatch,find('run_target_moe_boundE')) < call(dispatch,find('prepare_layer_projectionE'))
    names = ['run_target_dispatchI','target_attentionE','t8_frontI','t8_sparseI','t8_backILb1',
             'target_onehop_attentionE','target_onehopE','run_route_cE','engram12finish_layer']
    ledger={}
    for name in names:
        ledger[name]={}
        for role in ('cube','vector'):
            addr=find(name,role)
            sites=pcs(addr,r'WAIT_INTRA_BLOCKI.S\s+#28')
            if role=='cube' and name not in ('run_target_dispatchI','target_attentionE'):
                assert not sites, (name,sites)
            ledger[name][role]=dict(pc=hex(addr),size=table[addr][0],
                                    preloads=len(pcs(addr,'PRELOAD')),mix_second_wait=list(map(hex,sites)),
                                    ld_io=len(pcs(addr,'LD_IO')),dcci=len(pcs(addr,'DCCI')))
    assert ledger['target_onehopE']['vector']['dcci']==0
    assert all(ledger[n][r]['size']<=16384 for n in names for r in ('cube','vector'))
    assert 'finish_collapsed' not in syms[find('target_onehop_attentionE','vector')]
    assert not re.search(r'\bTRY_WAITI?\b',asm), "unexpected scalar spin"
    assert pcs(find('target_onehopE'),'SET_INTRA_BLOCKI.F') or 'SET_INTRA_BLOCK.F' in syms[find('target_onehopE')]
    # For Gate the producer is AIV0 of C18..29. H1 instead uses
    # two local #6/#22 arrivals followed by AIC #11 on the MTE2 path.
    cube = find("target_onehopE")
    pull = find("13pull_and_postE", "vector")
    front = find("t8_frontI")
    assert ledger["t8_sparseI"]["vector"]["size"] <= 10*1024
    assert ledger["t8_sparseI"]["vector"]["ld_io"] <= 128
    assert all(ledger["target_attentionE"][role]["preloads"] >= 3 for role in ("cube","vector"))
    assert len(pcs(pull,"PRELOAD")) >= 3
    issue = {}
    for name,addr,op in (
        ("bf16_quorum",pull,r'WAIT_FLAG_DEVI.S\s+#9'),
        ("gate_signal",pull,r'SET_INTRA_BLOCKI.S\s+#7'),
        ("gate_acquire",cube,r'WAIT_INTRA_BLOCKI.S\s+#7'),
        ("shared_acquire",cube,r'WAIT_INTRA_BLOCKI.S\s+#6'),
        ("qa_signal",pull,r'SET_INTRA_BLOCKI.S\s+#6'),
        ("qa_first",cube,r'WAIT_INTRA_BLOCKI.F\s+#6'),
        ("qa_second",cube,r'WAIT_INTRA_BLOCKI.F\s+#22'),
        ("qa_mte2",front,r'WAIT_FLAG_DEVI.MTE2\s+#11')):
        issue[name] = last(addr,op)
    assert issue["qa_first"] < issue["qa_second"]
    assert issue["bf16_quorum"] < issue["gate_signal"]
    pieces = {}
    for code in ("1ELb0","0ELb1","0ELb0"):
        part = "normalize_rowsILi320ELi1ELb" + code
        vf, = [pc for pc,(_,name) in table.items() if part in name]
        pieces[code] = hex(vf)
        assert ("VCADD.f32" in syms[vf]) == (code != "0ELb1")
        assert ("VCMAX.f32" in syms[vf]) == (code != "1ELb0")
        if code == "0ELb1":
            assert "SMEM_BAR.VST_VLD" in syms[vf]
    return dict(frontier={k:hex(v) for k,v in issue.items()},norm_vf=pieces,mode=mode, sha256=hashlib.sha256(image).hexdigest(), text_bytes=sec['.text'][1],
                order={k:hex(v) for k,v in order.items()}, stages=ledger,
                try_wait=len(re.findall(r'\bTRY_WAITI?\b',asm)))


if __name__=='__main__':
    print(json.dumps([audit(Path(sys.argv[1]),m) for m in 'AB'],indent=2))
