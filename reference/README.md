# Reference experiment

These tables describe the Week 2 run `run_20261225_120141_523867` and the Week 3 run `run_20261226_105515_283088`. They contain split metadata and aggregate results. The original images and individual model predictions stay outside the repository.

| Directory | Contents |
|---|---|
| [splits](splits/) | File paths relative to the original ZIP archives, labels, dimensions, MD5 identifiers, split and class ID |
| [test](test/) | Four baseline scores and their confusion matrices. The `ml` files refer to the random forest. |
| [paddy](paddy/) and [mango](mango/) | Optuna search, seed results, test confusion matrices, validation ablations and label budgets |

Rows of each confusion matrix are true varieties and columns are predicted varieties. We calculate macro F1 separately for each seed and report the mean and sample standard deviation across the three seeds. The app loads the seed with the highest validation macro F1 for each crop.

From the repository root, run `python check_results.py` to verify the results from the counts. Run `python 02_proposed_model.py --week2 reference --audit` with NumPy, pandas and Pillow to check the exact manifest hashes, class mappings and training subsets. The separate top-level `splits/` folder preserves an earlier experiment.

Source collections under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) are [PaddyVarietyBD v1](https://data.mendeley.com/datasets/tx277syzhm/1) by M. Tahsin et al. and [MangoImageBD v2](https://data.mendeley.com/datasets/hp2cdckpdr/2) by M. H. Ferdaus et al. The team removed exact duplicate files, assigned split and class IDs, and computed the metrics.
