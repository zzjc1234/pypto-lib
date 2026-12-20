"""Use recorded 511 output as the interface to the teardown/validation supervisor."""
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock,patch
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"prof"))
import t8_overlap_review as host


def cases(slot):
    # No subprocess, device, or writes to the measured slot.
    before, matched = (slot/"run.log").read_bytes().split(b", paired delta ",1)
    marker = [before.splitlines()[-1]+b", paired delta "+matched.splitlines()[0]+b"\n"]
    for kernel, review, want in [(0,0,0),(124,0,124),(0,1,1),(8,1,8)]:
        engine, post = Mock(), Mock()
        engine.__enter__ = Mock(return_value=engine)
        engine.__exit__ = Mock(return_value=False)
        engine.wait.return_value = kernel
        post.wait.return_value = review
        engine.stdout = marker*2
        with patch.object(host.subprocess,"Popen",side_effect=[engine,post]) as spawn, \
                patch.object(Path,"exists",return_value=False),patch.object(sys,"stdout") as sink:
            sink.buffer=BytesIO()
            assert host.run(slot,slot,slot/"agentx")==want
            assert spawn.call_count==2 and sink.buffer.getvalue()==b"".join(marker*2)
            engine.wait.assert_called_once()
            post.wait.assert_called_once()
    print("both process statuses, single validation, stdout preservation passed")


if __name__=="__main__":
    cases(Path(sys.argv[1]))
