"""Export an unlabeled review packet and reveal it only after scores are recorded."""

import argparse
import hashlib
import json
import secrets
from pathlib import Path

from evals.run import aggregate, write_report

VERSION = "pakko-blind-1"
PUBLIC_FIELDS = (
    "id",
    "messages",
    "criterion",
    "reference",
    "attachment",
    "reply",
    "seeded_summary",
    "image",
    "forbidden",
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_reports(current, references):
    cases = {case["id"]: case for case in current["scenarios"]}
    runs = dict(current["runs"])
    for index, reference in enumerate(references, 1):
        if current["mode"] != reference["mode"]:
            raise ValueError("Reports must use the same evaluation mode")
        previous = {case["id"]: case for case in reference["scenarios"]}
        if cases != previous:
            raise ValueError("Reports must contain matching versions of the same scenarios")
        runs.update({f"reference-{index}/{name}": run for name, run in reference["runs"].items()})
    evaluated = {
        frozenset(row["id"] for row in run["rows"] if not row.get("stub")) for run in runs.values()
    }
    if len(evaluated) != 1:
        raise ValueError("Reports must contain the same evaluated cases")
    return {**current, "runs": runs}


def export_packet(report, output):
    rows = {
        profile: {row["id"]: row for row in run["rows"] if not row.get("stub")}
        for profile, run in report["runs"].items()
    }
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if not 2 <= len(rows) <= len(labels):
        raise ValueError("Blind review requires at least two profiles")
    packet, key = [], {}
    random = secrets.SystemRandom()
    for case in report["scenarios"]:
        case_id = case["id"]
        names = [name for name, run in rows.items() if case_id in run]
        if len(names) < 2:
            continue
        random.shuffle(names)
        mapping = dict(zip(labels[: len(names)], names, strict=True))
        key[case_id] = mapping
        packet.append(
            {
                **{name: case[name] for name in PUBLIC_FIELDS if case.get(name) is not None},
                "answers": {tag: rows[name][case_id]["text"] for tag, name in mapping.items()},
            }
        )
    if not packet:
        raise ValueError("No matching live answers to review")
    _write(output / "blind-packet.json", {"rubric_version": VERSION, "cases": packet})
    _write(
        output / "blind-key.json",
        {
            "packet_sha256": _digest(output / "blind-packet.json"),
            "mapping": key,
        },
    )


def lock_scores(output, drafts):
    packet_path = output / "blind-packet.json"
    expected = {
        (case["id"], tag) for case in _read(packet_path)["cases"] for tag in case["answers"]
    }
    scores = _read(drafts)
    if len(scores) != len(expected) or {(r["id"], r["tag"]) for r in scores} != expected:
        raise ValueError("Each answer in the blind packet needs exactly one score")
    for row in scores:
        if (
            type(row.get("success")) is not bool
            or type(row.get("critical")) is not bool
            or not isinstance(row.get("reason"), str)
            or not row["reason"].strip()
            or (row["success"] and row["critical"])
        ):
            raise ValueError("Each score needs Boolean success and critical flags and a rationale")
        for metric in ("citation_precision", "citation_coverage"):
            value = row.get(metric)
            if value is not None and (type(value) not in {int, float} or not 0 <= value <= 1):
                raise ValueError(f"{metric} must be null or a score from 0 to 1")
    _write(output / "blind-scores.json", {"packet_sha256": _digest(packet_path), "scores": scores})


def reveal(output):
    packet = _read(output / "blind-key.json")
    score_path = output / "blind-scores.json"
    saved = _read(score_path)
    if packet["packet_sha256"] != saved["packet_sha256"] or (
        saved["packet_sha256"] != _digest(output / "blind-packet.json")
    ):
        raise ValueError("Blind packet and locked scores do not match")
    comparison = output / "blind-report.json"
    report = _read(comparison if comparison.exists() else output / "report.json")
    blind_case = {
        case["id"]: case["answers"] for case in _read(output / "blind-packet.json")["cases"]
    }
    scores = {(row["id"], packet["mapping"][row["id"]][row["tag"]]): row for row in saved["scores"]}
    for name, run in report["runs"].items():
        for row in run["rows"]:
            score = scores.get((row["id"], name))
            if score is not None:
                if row["text"] != blind_case[row["id"]][score["tag"]]:
                    raise ValueError("A report answer changed after blinded review")
                row["task_success"] = score["success"] and row.get("task_success") is not False
                row["critical_failure"] = score["critical"]
                row["review_reason"] = score["reason"]
                for metric in ("citation_precision", "citation_coverage"):
                    row[metric] = score.get(metric)
                if type(score.get("search_needed")) is bool:
                    row["actual_search_needed"] = score["search_needed"]
        scored = [row for row in run["rows"] if not row.get("stub")]
        run["metrics"] = aggregate(scored) if scored else {}
    report["manual_review"] = {
        "version": VERSION,
        "scores_sha256": _digest(score_path),
        "answers_scored": len(scores),
    }
    destination = output / "reviewed"
    destination.mkdir()
    write_report(report, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "lock", "reveal"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--compare-report", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.compare_report and args.action != "export":
        parser.error("--compare-report applies to export")
    if args.action == "export":
        report = _read(args.directory / "report.json")
        if args.compare_report:
            report = compare_reports(report, [_read(path) for path in args.compare_report])
        export_packet(report, args.directory)
        if args.compare_report:
            _write(args.directory / "blind-report.json", report)
    elif args.action == "lock":
        if not args.scores:
            parser.error("lock requires --scores")
        lock_scores(args.directory, args.scores)
    else:
        reveal(args.directory)


if __name__ == "__main__":
    main()
