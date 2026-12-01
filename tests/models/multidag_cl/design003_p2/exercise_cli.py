"""Exercise the published CLI with interruption, lock and round-trip checks."""

import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
import torch

from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.workflows.benchmarks.run_merc_design003_p2 import ARMS, GROUP


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


def main(logs):
    logs = Path(logs).resolve()
    logs.mkdir(parents=True, exist_ok=False)
    market = uuid4().hex[:8]
    date = "20261201"
    root = Path("tmp/design003_p2") / date / (GROUP + "_cpu")
    cli = [sys.executable, "-B", "-m", "scripts.workflows.benchmarks.run_merc_design003_p2"]
    ids = {name: "r2_" + name + "_" + market for name in ("continuous", "resumed")}
    env = {**os.environ, "MPLCONFIGDIR": str(logs / "mpl")}

    def call(log, action, name=None, *flags, error=None):
        args = list(flags)
        if name:
            args += ["--date", date, "--batch-id", ids[name]]
            if action != "smoke":
                args += ["--mode", "synthetic"]
        completed = subprocess.run([*cli, action, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        (logs / (log + ".log")).write_bytes(completed.stdout)
        if error:
            assert completed.returncode != 0 and error in completed.stdout.decode(errors="replace"), log
        elif completed.returncode:
            raise RuntimeError(completed.stdout.decode(errors="replace"))
        print(log, completed.returncode, flush=True)
        return completed.stdout

    call("plan", "plan")
    call("continuous", "smoke", "continuous")
    call("training_pause", "smoke", "resumed", "--pause-after", "1")
    state = json.loads(call("training_status", "status", "resumed"))
    assert state["phase"] == "TRAINING_INTERRUPTED" and state["arms"]["P2"] == "RUNNING"
    lock_path = (root / "manifests/batches" / ids["resumed"] / "owner.lock").resolve()
    script = ("import sys; from pathlib import Path\n"
              "from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock\n"
              "with batch_lock(Path(sys.argv[1])):\n print('locked', flush=True); sys.stdin.readline()\n")
    holder = subprocess.Popen([sys.executable, "-B", "-c", script, str(lock_path)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        blocked = subprocess.run(cli + ["resume-training", "--mode", "synthetic", "--date", date,
            "--batch-id", ids["resumed"]], capture_output=True)
        (logs / "competition.log").write_bytes(blocked.stdout + blocked.stderr)
        assert blocked.returncode != 0 and b"lock" in blocked.stderr.lower()
    finally:
        holder.communicate("\n", timeout=10)
    call("training_recovery_analysis_pause", "resume-training", "resumed", "--pause-analysis",
         error="synthetic analysis interruption")
    pending = json.loads(call("analysis_status", "status", "resumed"))
    assert pending["phase"] == "ANALYSIS_INTERRUPTED" and set(pending["arms"].values()) == {"COMPLETE"}
    committed = pending["result_sha256"]
    call("analysis_recovery", "resume-analysis", "resumed")
    state = json.loads(call("published_status", "status", "resumed"))
    assert state["phase"] == "PUBLISHED" and state["result_sha256"] == committed
    call("duplicate_start", "smoke", "resumed", error="already exists")
    collected = json.loads(call("collect", "collect", "resumed"))
    archive = collected["archive"]
    call("verify_redraw", "verify", None, archive, "--redraw-dir", str(logs / "redraw"))
    evidence = {"archive": archive, "arms": {}, "continuous": ids["continuous"], "resumed": ids["resumed"]}
    for arm in ARMS:
        paths = [root / "runs" / (arm.lower().replace("-", "_") + "_s100_" + batch) for batch in ids.values()]
        result = [json.loads((p / "result.json").read_text(encoding="utf-8")) for p in paths]
        last = [load_checkpoint(p / "checkpoints/last_model.pt", "cpu") for p in paths]
        keys = ("model_state_dict", "optimizer_state_dict", "rng_state", "selector", "batch_pairing", "initialization")
        assert all(exact(last[0][k], last[1][k]) for k in keys)
        assert all(exact(result[0][k], result[1][k]) for k in ("Best", "E30", "optimizer_steps"))
        evidence["arms"][arm] = {"exact": [*keys, "Best", "E30"], "updates": result[0]["optimizer_steps"]}
    (logs / "cli_evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
