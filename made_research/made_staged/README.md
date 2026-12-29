# made_staged: staged MAD-E (train each pool separately -> save logits + GNN weights -> combine)

Same two-stage idea as `made_large_graphs/` (train/export, then ensemble from saved logits), one level deeper: one directory per diversity **axis** (pool).

| file | role |
|---|---|
| `store.py` | on-disk layout `artifacts/made_logits/<dataset>/<llm>_<protocol>_seed<s>_rep<r>/<axis>/<member>_{logits,gnn}.pt`, fingerprints, loaders |
| `members.py` | the 68 members, grouped by axis (init 5, encoder 25, view 10, propagation 10, input 8, objective 10); weights of the best epoch are kept |
| `export_axis.py` | **stage 1** - trains one member at a time, saves logits + weights, skips up-to-date members, frees GPU memory after each member |
| `combine.py` | **stage 2** - loads only logits; uniform / uniform_screened / learnable / learnable_screened for all, init (=DIVERGE-1), each axis, leave-one-axis-out |
| `verify_weights.py` | rebuilds GNNs from the saved `.pt` files and checks that they reproduce the saved logits (53 of 68 members checked, max diff ~1e-6) |
| `progress.py` | members exported per (dataset, seed, rep) out of 68 |
| `run_made_staged.bat` | whole pipeline, one process per axis; env overrides: COMBOS, REPS, AXES, HEADS, LEARNABLE_SUBSETS, PROTOCOL, SAVE_WEIGHTS, OVERWRITE |

Notes
* the learnable head receives the **split seed** (a different seed silently selects another 60/20/20 split - see the bug fixed in `run_more_datasets.head`).
* `_work/` inside every run directory is scratch (copied link-predictor scores, core member cache); safe to delete.
* distillation members need the `init` axis exported first (teacher = mean of the init logits); the .bat runs the axes in that order.
* `--protocol semi` uses the public split with the base-arm embeddings (SemiTask); supervised is the default.
