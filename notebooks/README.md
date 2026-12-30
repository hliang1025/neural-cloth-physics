# Jupyter experiments

Use executable .ipynb notebooks for exploration and training runs. The [engineering notebook](../engineering_notebook/README.md) holds concise findings, equations and decisions.

| Phase | Planned notebook | Experiment |
| --- | --- | --- |
| 2 | 01_inspect_trajectories.ipynb | Replay a sample, check units and verify disjoint trajectory splits. |
| 3 | 02_train_mlp.ipynb | Train the fixed-mesh baseline, inspect loss curves and replay held-out predictions. |
| 4 | 03_train_gnn.ipynb | Inspect edge features, train the message-passing model and compare with the MLP. |
| 5 | 04_compare_rollouts.ipynb | Plot error by horizon, physical violations and latency on identical releases. |

## Reproducing a run

- Select the project environment as the kernel. Import shared data, model, training and evaluation functions from neural_cloth so PowerShell and Jupyter run the same experiments.
- Record the configuration, dataset split, seed, Git revision, device and package versions. Fit normalization on training trajectories only.
- Start with a short run in Jupyter. Use the same configuration for longer command-line runs and reload the resulting checkpoint for analysis.
- Restart the kernel and run all cells before committing. Keep large outputs and weights local. Link selected results from the engineering notebook.
