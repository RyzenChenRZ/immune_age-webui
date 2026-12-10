# Data

This folder intentionally does **not** contain the cohort data in the public repository.

- `immune_age_deidentified.csv` is generated locally from the controlled source file with
  `python -m scripts.make_deidentified_data`. It is ignored by Git and is not published.
- `data/private/` is also ignored and may contain the raw source file. Never commit it.
- The deployable model and all metrics live in `artifacts/`; the Web application does not
  need CSV data at runtime.

For collaborators who need to retrain, obtain the data through the applicable ethics
approval / data-sharing agreement, then generate the CSV locally:

```bash
uv run python -m scripts.make_deidentified_data
uv run python -m training.select_features
uv run python -m training.train
```

De-identified data can still be indirectly identifying in a small cohort (age + rare
laboratory profiles). Do not send it to public GitHub, public CI, or a public container
registry.
