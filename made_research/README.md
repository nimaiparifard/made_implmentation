# made_research

Quick, self-contained study of ideas that might improve DIVERGE (see `made_research_report_fa.pdf`).

**No existing project file was modified.** Everything new is in this folder; it only *imports* `made.core`
(cached LoRA embeddings and cached DIVERGE-1 members).

| file | what it does |
|---|---|
| `ideas.py` | implementations I1–I8: Correct&Smooth, entropy-weighted ensemble, early fusion, ABTT embeddings, APPNP/SIGN members, negative-correlation training, ensemble self-distillation, Caruana selection |
| `run_ideas.py` | runs all ideas on cora/citeseer x seeds 42-45 -> `results/ideas_all_<llm>.csv` (resumable) |
| `analyze.py` | paired comparison with D1 (+ Holm) -> `results/ideas_summary_<llm>.csv` |
| `control_collapse.py` | control: collapsed-member filter / ABTT-only pool -> `results/control_collapse.csv` |
| `build_report.py` | builds the Persian PDF (uses `report/full_report/h.py` for CSS/tables) |

Run from the repo root: `python -m made_research.run_ideas --llm llama_3.2_1B`, then `python -m made_research.analyze`,
`python -m made_research.build_report`.

Protocol: train labels only; every configuration is selected on validation accuracy; test is reported only.

## Ensemble-innovation study (`ensemble_innovation_report_fa.pdf`)
| file | what it does |
|---|---|
| `library.py` | 68-member multi-axis diversity library per task (init / encoder / view / propagation / input / objective), cached in `cache/` |
| `glide.py`, `run_glide.py` | GLIDE: graph-local dynamic ensemble (PPR-diffused validation competence, leave-one-out selection) + baselines/ablations |
| `run_axes.py`, `analyze_axes.py` | per-axis effect with size-matched homogeneous controls, leave-one-axis-out |
| `run_glide2.py`, `run_axis_select.py` | GLIDE on axis groups; validation-greedy axis selection (both negative) |
| `analyze_glide.py`, `build_report2.py` | paired tests (Holm) and the Persian report |
