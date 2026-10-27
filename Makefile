.PHONY: test compile bench-dry demo

test:
	python -m pytest -q

compile:
	python -m py_compile compiler.py diagnostics.py benchmarks/*.py DSL/*.py IR_Definition/*.py KernelGenerate/*.py optimizer/*.py reference/*.py

bench-dry:
	python -m benchmarks.run_benchmarks --dry-run --quick --output-dir results_dry

demo:
	python examples/compile_demo.py --device cpu
