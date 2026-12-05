"""Phase 7 unit tests for benchmark reporting and ECE calibration calculation."""

from pathlib import Path

from voiceguard.bench import compute_calibration, run_benchmark


def test_compute_calibration_perfect_and_empty() -> None:
    empty = compute_calibration([], [])
    assert empty["count"] == 0
    assert empty["ece"] == 0.0

    # 10 samples at 0.85 confidence with 8/10 positives -> gap ~0.05
    scores = [0.85] * 10
    labels = [1] * 8 + [0] * 2
    cal = compute_calibration(scores, labels)
    assert cal["count"] == 10
    assert abs(float(cal["ece"]) - 0.05) < 1e-4


async def test_run_benchmark_small_writes_json_and_md(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    work_dir = tmp_path / "work"
    report = await run_benchmark(
        num_calls=400,
        results_dir=res_dir,
        work_dir=work_dir,
    )
    assert report["num_calls"] == 400
    assert report["verify_log_ok"] is True
    assert (res_dir / "benchmark_report.json").exists()
    assert (res_dir / "benchmark_report.md").exists()
    assert report["train_seed"] != report["eval_seed"]
