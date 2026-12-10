"""Where an experiment writes its results.

Every experiment gets one folder under ``runs/``. It always contains:

* ``config.json``   the settings the run was started with
* ``metrics.json``  the final numbers
* ``log.csv``       one row per logged training step (if the experiment logs any)
* figures as PNG

Results are plain files on purpose: they can be opened without any account or service,
compared with ``diff``, and collected from the whole class.
"""
import csv
import json
import time
from pathlib import Path


class Run:
    def __init__(self, experiment: str, name: str | None = None, root: str = "runs", config: dict | None = None):
        name = name or time.strftime("%Y%m%d-%H%M%S")
        self.dir = Path(root) / experiment / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self._log_rows: list[dict] = []
        self._start = time.time()
        if config is not None:
            self.save_json("config.json", config)

    def path(self, filename: str) -> Path:
        return self.dir / filename

    def save_json(self, filename: str, data: dict) -> None:
        self.path(filename).write_text(json.dumps(data, indent=2, default=str) + "\n")

    def log(self, **row) -> None:
        """Record one row of training progress; written to ``log.csv`` by ``finish``."""
        self._log_rows.append(row)

    def finish(self, metrics: dict) -> dict:
        metrics = {**metrics, "seconds": round(time.time() - self._start, 1)}
        self.save_json("metrics.json", metrics)
        if self._log_rows:
            with self.path("log.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self._log_rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(self._log_rows)
        print(f"results written to {self.dir}/")
        return metrics
