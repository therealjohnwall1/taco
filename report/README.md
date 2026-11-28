# Final report and presentation sources

Build the NeurIPS-style report:

```bash
cd report
latexmk -pdf -interaction=nonstopmode main.tex
```

Build the Beamer presentation:

```bash
cd presentation
latexmk -pdf -interaction=nonstopmode main.tex
```

Regenerate derived benchmark figures after updating `results/benchmark_results.csv`:

```bash
python report/generate_report_figures.py
cp report/figures/*.png presentation/figures/
```

The report uses the official NeurIPS 2023 style file in `report/`. The presentation uses the installed Metropolis Beamer theme.
