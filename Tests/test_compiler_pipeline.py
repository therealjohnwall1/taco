import numpy as np
import pytest

from compiler import compile_and_run, compile_module
from IR_Definition.ir import Graph
from reference.executor import execute


def make_graph(m=8, n=6, k=4):
    graph = Graph()
    a = graph.input("A", (m, k))
    b = graph.input("B", (k, n))
    bias = graph.input("bias", (n,))
    out = graph.relu(graph.bias_add(graph.matmul(a, b), bias))
    graph.set_outputs([out])
    return graph


def make_inputs(m=8, n=6, k=4):
    rng = np.random.default_rng(0)
    return {
        "A": rng.normal(size=(m, k)).astype(np.float32),
        "B": rng.normal(size=(k, n)).astype(np.float32),
        "bias": rng.normal(size=(n,)).astype(np.float32),
    }


def test_compile_module_produces_triton_artifact_for_supported_graph():
    artifact = compile_module(make_graph(), optimize_graph=False)
    assert artifact.backend == "triton"
    assert artifact.triton_source is not None
    assert artifact.tile_config is not None
    assert "tl.dot" in artifact.triton_source
    assert "backend=triton" in artifact.summary()


def test_compile_module_reports_reference_fallback_for_unsupported_graph():
    graph = Graph()
    a = graph.input("A", (4, 4))
    b = graph.input("B", (4, 4))
    left = graph.matmul(a, b)
    right = graph.matmul(b, a)
    graph.set_outputs([graph.add(left, right)])
    artifact = compile_module(graph, optimize_graph=False)
    assert artifact.backend == "reference"
    assert artifact.fusion_error is not None


def test_compile_and_run_cpu_matches_reference_executor():
    graph = make_graph()
    inputs = make_inputs()
    expected = execute(graph, inputs)
    result = compile_and_run(make_graph(), inputs, device="cpu", optimize_graph=False)
    assert result.backend == "reference-cpu"
    np.testing.assert_allclose(result.outputs[0], expected[0], rtol=1e-5, atol=1e-6)


def test_strict_cuda_device_raises_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr("compiler._cuda_ready", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA execution requested"):
        compile_and_run(make_graph(), make_inputs(), device="cuda", optimize_graph=False)


def test_compile_module_records_pipeline_stage_times():
    artifact = compile_module(make_graph(), optimize_graph=True)
    assert artifact.trace is not None
    assert "optimize" in artifact.trace.stage_times_ms
    assert "fusion_match" in artifact.trace.stage_times_ms
    assert "tile_select_and_codegen" in artifact.trace.stage_times_ms


def test_verbose_compile_and_run_logs_pipeline(capsys):
    result = compile_and_run(make_graph(), make_inputs(), device="cpu", optimize_graph=False, verbose=True)
    assert result.backend == "reference-cpu"
    output = capsys.readouterr().out
    assert "compile: backend=triton" in output
    assert "execute: backend=reference-cpu" in output
    assert "trace:" in output


def test_compile_artifact_exports_structured_diagnostics():
    artifact = compile_module(make_graph(), optimize_graph=False)
    exported = artifact.to_dict(include_source=True)
    assert exported["backend"] == "triton"
    assert exported["tile_config"]["block_m"] > 0
    assert "fusion_match" in exported["stage_times_ms"]
    assert "tl.dot" in exported["triton_source"]


def test_compile_demo_script_executes_on_cpu():
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "examples/compile_demo.py", "--device", "cpu"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "backend=reference-cpu" in completed.stdout
    assert "output_shape=(8, 4)" in completed.stdout


def test_compile_module_handles_varying_batch_sizes():
    from compiler import compile_module

    artifacts = []
    for batch in (8, 32, 128):
        g = Graph()
        a = g.input("A", (batch, 16))
        b = g.input("B", (16, 4))
        g.set_outputs([g.matmul(a, b)])
        artifacts.append(compile_module(g, optimize_graph=False))
    assert [artifact.fusion_plan.shape[0] for artifact in artifacts] == [8, 32, 128]
    assert len({artifact.tile_config.block_m for artifact in artifacts}) >= 1
