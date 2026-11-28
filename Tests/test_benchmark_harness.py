import pytest
import csv
import json

from benchmarks.benchmark import WORKLOADS, build_workload_graph, dry_run_results, write_results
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


def test_dry_run_results_include_schema_and_tile_configs():
    rows = dry_run_results(quick=True, shape_filter="square_small")
    assert len(rows) == len(WORKLOADS) * 4
    assert {row["variant"] for row in rows} == {
        "torch_unfused",
        "torch_compile_unfused",
        "fused_shape_aware",
        "fused_fixed_tile",
    }
    assert all("median_ms" in row and "tflops" in row for row in rows)
    shape_row = next(row for row in rows if row["variant"] == "fused_shape_aware")
    assert shape_row["block_m"] > 0
    fixed_row = next(row for row in rows if row["variant"] == "fused_fixed_tile")
    assert fixed_row["block_m"] == 128


def test_dry_run_schema_includes_iqr_latency_field():
    row = dry_run_results(quick=True, shape_filter="square_small")[0]
    assert "iqr_ms" in row
    assert "l2_rel_error" in row


def test_latex_export_escapes_underscores(tmp_path):
    from benchmarks.plot_benchmarks import write_latex_table

    path = write_latex_table(
        [
            {
                "workload": "matmul_bias",
                "shape_name": "square_small",
                "variant": "fused_shape_aware",
                "time_ms": "1.25",
                "speedup_vs_unfused": "2.0",
                "tflops": "3.5",
            }
        ],
        tmp_path,
    )
    text = path.read_text()
    assert "matmul\\_bias" in text
    assert "fused\\_shape\\_aware" in text
    assert "\\begin{tabular}" in text


def test_variant_exclusion_removes_rows_in_dry_run():
    rows = dry_run_results(quick=True, shape_filter="square_small", exclude_variants=("fused_fixed_tile",))
    variants = {row["variant"] for row in rows}
    assert "fused_fixed_tile" not in variants
    assert "fused_shape_aware" in variants


def test_transformer_suite_includes_ffn_presets_in_dry_run():
    rows = dry_run_results(shape_filter="bert_base", suite="transformer")
    shapes = {row["shape_name"] for row in rows}
    assert "bert_base_ffn_expand" in shapes
    assert "bert_base_ffn_project" in shapes
    assert all(row["shape_name"].startswith("bert_base") for row in rows)


def test_cache_flush_parameter_is_threaded_through_benchmark_api():
    import inspect
    from benchmarks.benchmark import benchmark_one, run_benchmarks

    assert "flush_cache" in inspect.signature(benchmark_one).parameters
    assert "flush_cache" in inspect.signature(run_benchmarks).parameters


def test_dry_run_schema_includes_wall_and_kernel_time():
    row = dry_run_results(quick=True, shape_filter="square_small")[0]
    assert "time_ms" in row
    assert "wall_time_ms" in row


def test_launch_count_chart_is_generated_when_matplotlib_available(tmp_path):
    pytest.importorskip("matplotlib")
    from benchmarks.plot_benchmarks import plot

    rows = [
        {"workload": "matmul", "shape_name": "s", "variant": "torch_unfused", "time_ms": "1", "kernel_launches": "3", "tflops": "1"},
        {"workload": "matmul", "shape_name": "s", "variant": "fused_shape_aware", "time_ms": "1", "kernel_launches": "1", "tflops": "1"},
    ]
    written = plot(rows, tmp_path)
    assert any(path.name == "kernel_launch_count.png" for path in written)
