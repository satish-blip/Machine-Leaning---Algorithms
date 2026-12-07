"""Background jobs: the UI's Run buttons start scripts/rag_check.py on a saved config.

Running the very same script the terminal uses keeps UI and CLI results
identical, and long runs (sampling, embedding, evaluation) do not block the UI.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

RAG_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = RAG_ROOT / "scripts" / "rag_check.py"


@dataclass
class Job:
    name: str
    cmd: list[str]
    log_path: Path
    config_path: Path
    proc: subprocess.Popen
    started: float = field(default_factory=time.time)

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return self.proc.poll()

    def log(self, tail: int = 200) -> str:
        try:
            lines = self.log_path.read_text(errors="ignore").splitlines()
        except FileNotFoundError:
            return ""
        return "\n".join(lines[-tail:])

    def cancel(self) -> None:
        if self.running:
            self.proc.terminate()

    @property
    def elapsed(self) -> float:
        return time.time() - self.started


def start(name: str, subcommand: str, cfg, extra: list[str] | None = None) -> Job:
    """Save ``cfg`` and run ``rag_check.py <subcommand> -c <saved config> [extra]``."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    jobs_dir = cfg.path(cfg.runs_dir) / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    config_path = cfg.save(jobs_dir / f"{stamp}_{subcommand}.yaml")
    log_path = jobs_dir / f"{stamp}_{subcommand}.log"
    cmd = [sys.executable, "-u", str(SCRIPT), subcommand, "-c", str(config_path)] + (extra or [])
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    log = open(log_path, "w")
    log.write("$ " + " ".join(cmd[2:]).replace(str(RAG_ROOT) + "/", "") + "\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=RAG_ROOT, env=env)
    return Job(name, cmd, log_path, config_path, proc)
