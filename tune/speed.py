"""Compare two UCI binaries at fixed nodes, including all emitted search data."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess

from tune.openings import SHA, SIZES


def commands(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("expected the original R595 development pool")
    lines = ["uci", "isready"]
    for op in json.loads(data)["speed"]:
        lines.extend(
            [
                "ucinewgame",
                "position startpos moves " + " ".join(op["moves"]),
                "go nodes 32000",
            ]
        )
    return ("\n".join(lines + ["quit"]) + "\n").encode()


def cpu():
    # No parallel children. Include process startup, UCI and hash clears.
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def validate(output, count):
    lines = output.splitlines()
    reports = [line for line in lines if line.startswith(b"info depth ")]
    if (
        lines.count(b"uciok") != 1
        or lines.count(b"readyok") != 1
        or b"CRITICAL ERROR" in output
        or len(reports) != count
        or any(b" nodes 32000 pv " not in line for line in reports)
        or sum(line.startswith(b"info string qnodes ") for line in lines) != count
        or sum(bool(re.fullmatch(rb"bestmove [a-i]\d[a-i]\d", line)) for line in lines)
        != count
    ):
        raise ValueError("incomplete fixed-node UCI output")


def compare(old, new, model, payload):
    extra = [] if model is None else ["--model", str(model)]
    count = SIZES["speed"]
    rates = []
    reference = None
    for binary in (old, new, new, old):
        start = cpu()
        output = subprocess.run(
            [str(binary.resolve()), *extra],
            input=payload,
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
        seconds = cpu() - start
        validate(output, count)
        if reference is None:
            reference = output
        elif output != reference:
            raise ValueError(f"fixed-node UCI output changed for {binary}")
        rates.append(count * 32000 / seconds)
    return dict(
        model=str(model) if model else "B0",
        uci_sha256=hashlib.sha256(reference).hexdigest(),
        nps=[round(x) for x in rates],
        change=(rates[1] + rates[2]) / (rates[0] + rates[3]) - 1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    report = compare(args.old, args.new, args.model, commands(args.pool))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
