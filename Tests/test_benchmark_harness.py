import csv
import json

from benchmarks.benchmark import WORKLOADS, build_workload_graph, write_results
from KernelGenerate.fusion import match_gemm_epilogue


def test_all_benchmark_workloads_match_fused_scope():
    for workload in WORKLOADS:
        graph = build_workload_graph(workload, 17, 23, 31)
        plan = match_gemm_epilogue(graph)
        assert plan.shape == (17, 23, 31)
        assert plan.output.shape == (17, 23)


def test_activation_workloads_include_expected_epilogues():
    graph = build_workload_graph(
        next(w for w in WORKLOADS if w.name == "matmul_bias_relu"), 8, 8, 8
    )
    plan = match_gemm_epilogue(graph)
    assert len(plan.epilogues) == 2
    assert [op.external.name if op.external else None for op in plan.epilogues] == ["bias", None]


def test_write_results_creates_csv_json_and_metadata(tmp_path):
    csv_path, json_path = write_results(
        [
            {
                "workload": "matmul",
                "variant": "torch_unfused",
                "time_ms": 1.0,
                "speedup_vs_unfused": 1.0,
            }
        ],
        tmp_path,
    )
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["workload"] == "matmul"
    assert json.loads(json_path.read_text())[0]["variant"] == "torch_unfused"
    assert (tmp_path / "run_metadata.json").exists()
