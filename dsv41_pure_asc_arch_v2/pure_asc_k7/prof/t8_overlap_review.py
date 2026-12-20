"""Overlap CPU validation with host teardown after AgentX has closed its final receipt."""
import json
from pathlib import Path
import subprocess
import sys


def review(frozen, out):
    python = [sys.executable, "-B"]
    subprocess.run(python + [frozen/"decode_pmu_summary.py",out],check=True)
    subprocess.run(python + [frozen/"review_draft3l.py",out],check=True)
    subprocess.run(python + [frozen/"review_t8.py",out,frozen/"slot520-receipts.json"],check=True)


def run(frozen, inputs, out):
    if out.exists():
        raise FileExistsError(out)
    cmd = [frozen/"e2e_k7_tp8_8c", "--run-agentx-tail-e2e", inputs, frozen,
           frozen/"activation-lut.bin", out]
    proc = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as engine:
        # Never start a postprocessor inside either timed region. The
        # flushed line follows pmu.finish, record_hc_arrival and write_summary.
        for line in engine.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            if (proc is None and b"Mode A six-step ACL span/step" in line and
                    b", paired delta " in line and (out/"diagnostic-result.json").is_file()):
                manifest = json.loads((out/"diagnostic-result.json").read_text())
                if manifest.get("complete"):
                    proc = subprocess.Popen([sys.executable,"-B",__file__,"--review",out])
        status = engine.wait()
    if proc is None:
        if status:
            return status
        review(frozen,out)
        return 0
    post = proc.wait()
    return status or post


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    if sys.argv[1]=="--review":
        review(base,Path(sys.argv[2]))
    else:
        sys.exit(run(base,Path(sys.argv[1]),Path(sys.argv[2])))
