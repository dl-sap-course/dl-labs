"""Gather the results of many runs into one table.

    python -m dllabs.tools.collect runs/flow_matching_2d
    python -m dllabs.tools.collect runs/flow_matching_2d --csv sweep.csv
    python -m dllabs.tools.collect runs/learning_curve --plot n_train test_accuracy --by model --log-x --where shuffle_pixels=False hidden=128

Each run folder contributes one row: its settings (from ``config.json``) and its final numbers
(from ``metrics.json``). Nested numbers get dotted names, such as ``energy_distance.1 step``.
Used for class sweeps: every pair runs one setting, the folders are put together, and one
command gives the table to plot. ``--plot X Y`` draws Y against X, one line per value of ``--by``,
through the average over the runs that share a point (each run is also drawn as a dot).
``--where key=value`` keeps only the runs whose setting has that value, so that runs of another part
of the lab in the same folder stay out of the picture.
"""
import argparse
import csv
import json
import sys
from pathlib import Path


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def collect(root: str | Path) -> list[dict]:
    rows = []
    for metrics in sorted(Path(root).rglob("metrics.json")):
        row = {"run": str(metrics.parent.relative_to(root))}
        config = metrics.parent / "config.json"
        if config.exists():
            row.update(flatten(json.loads(config.read_text())))
        row.update(flatten(json.loads(metrics.read_text())))
        rows.append(row)
    return rows


def keep(rows: list[dict], where: list[str]) -> list[dict]:
    """Rows whose settings match every ``key=value`` in ``where`` (compared as text)."""
    conditions = [w.split("=", 1) for w in where]
    for c in conditions:
        if len(c) != 2:
            raise SystemExit(f"--where needs key=value, got {c[0]!r}")
    return [r for r in rows if all(str(r.get(k)) == v for k, v in conditions)]


def plot(rows: list[dict], x: str, y: str, by: str | None, path: str, log_x: bool = False) -> dict:
    """Draw ``y`` against ``x``, one line per value of ``by``; return the averages that were drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dllabs.viz  # noqa: F401  (the course's picture style)
    missing = [k for k in (x, y, by) if k and not any(k in r for r in rows)]
    if missing:
        raise SystemExit(f"no run has {', '.join(missing)}; the columns are: {', '.join(dict.fromkeys(k for r in rows for k in r))}")
    groups: dict = {}
    for r in rows:
        if x in r and y in r:
            groups.setdefault(r.get(by) if by else "", {}).setdefault(float(r[x]), []).append(float(r[y]))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    averages = {}
    for label, points in sorted(groups.items(), key=lambda kv: str(kv[0])):
        xs = sorted(points)
        mean = [sum(points[v]) / len(points[v]) for v in xs]
        line, = ax.plot(xs, mean, marker="o", label=str(label) if by else None)
        for v in xs:
            ax.scatter([v] * len(points[v]), points[v], s=12, color=line.get_color(), alpha=0.5)
        averages[str(label)] = dict(zip(xs, mean))
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(alpha=0.3)
    if by:
        ax.legend(title=by, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return averages


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="a folder that contains run folders")
    p.add_argument("--csv", default=None, help="write the table to this file instead of printing it")
    p.add_argument("--where", nargs="+", default=[], metavar="KEY=VALUE", help="keep only runs with these settings")
    p.add_argument("--plot", nargs=2, default=None, metavar=("X", "Y"), help="draw column Y against column X")
    p.add_argument("--by", default=None, help="with --plot: one line per value of this column")
    p.add_argument("--log-x", action="store_true", help="with --plot: logarithmic X axis")
    p.add_argument("--png", default="plot.png", help="with --plot: the picture to write (default plot.png)")
    args = p.parse_args(argv)
    rows = keep(collect(args.root), args.where)
    if not rows:
        print(f"no runs found under {args.root}" + (f" with {' '.join(args.where)}" if args.where else ""))
        return rows
    if args.plot:
        averages = plot(rows, *args.plot, args.by, args.png, args.log_x)
        print(f"{len(rows)} runs; averages of {args.plot[1]} drawn in {args.png}:")
        for label, points in averages.items():
            print(f"  {label:>12s}  " + "   ".join(f"{x:g}: {v:.4g}" for x, v in points.items()))
        return rows
    columns = list(dict.fromkeys(k for r in rows for k in r))
    out = open(args.csv, "w", newline="") if args.csv else sys.stdout
    writer = csv.DictWriter(out, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    if args.csv:
        out.close()
        print(f"{len(rows)} runs written to {args.csv}")
    return rows


if __name__ == "__main__":
    main()
