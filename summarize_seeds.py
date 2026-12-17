"""Mean, sample SD and two-sided exact paired sign-flip tests on unrounded metrics."""
import argparse
import itertools
import json
import statistics
from pathlib import Path


def exact_paired_pvalue(differences):
    observed = abs(statistics.mean(differences))
    permutations = [abs(statistics.mean(s * d for s, d in zip(signs, differences)))
                    for signs in itertools.product((-1, 1), repeat=len(differences))]
    return sum(x >= observed - 1e-12 for x in permutations) / len(permutations)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", nargs=3, required=True, help="metrics.json for seeds 0,1,2 in order")
    parser.add_argument("--bfr", nargs=3, required=True, help="metrics.json for matching seeds 0,1,2")
    parser.add_argument("--output", default="runs/seed_summary.json")
    args = parser.parse_args()
    groups = {name: [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
              for name, paths in (("baseline", args.baseline), ("bfr", args.bfr))}
    keys = ("P", "R", "F1", "mAP50", "mAP50_95")
    output = {name: {key: {"mean": statistics.mean(row[key] for row in rows),
                          "sample_sd": statistics.stdev(row[key] for row in rows)} for key in keys}
              for name, rows in groups.items()}
    output["two_sided_exact_paired_p"] = {key: exact_paired_pvalue(
        [b[key] - a[key] for a, b in zip(groups["baseline"], groups["bfr"])])
        for key in ("mAP50", "mAP50_95")}
    output["pairing"] = "Input order: seeds 0,1,2; dataset splits must be identical"
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
