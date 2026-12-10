# Retrospective septal calcium reanalysis

The source data were released with Farokhi Moghadam et al. (2025), *Cholinergic dynamics in the septo-hippocampal system provide phasic multiplexed signals for spatial novelty and correlate with behavioral states*, [DOI: 10.1523/JNEUROSCI.0133-25.2025](https://doi.org/10.1523/JNEUROSCI.0133-25.2025).

## Reproduce

From the repository root, after installing `requirements.txt`:

```sh
python real_data/moghadam/download.py --output data/moghadam
python -m real_data.moghadam.validation.run \
  --data data/moghadam \
  --lock real_data/moghadam/dataset_lock.json \
  --output outputs/moghadam
python real_data/moghadam/verify_evidence.py
python -m pytest -q real_data/moghadam/tests
```

The downloader checks the original public archive's length (611,497,723 bytes) and SHA-256. The dataset lock additionally checks the individual session files. Use a fresh output directory for each run. The third-party archive and extracted session data are not redistributed. The source dataset repository is [dannenberglab/Cholinergic-dynamics-in-spatial-exploration](https://github.com/dannenberglab/Cholinergic-dynamics-in-spatial-exploration), pinned at `f95103f1788d16bd0da75a025198fb8d2bf59814`. The original numerical implementation is unchanged and matches the source commit recorded in the freeze manifest. The compact evidence was produced using Python 3.10.12, NumPy 2.2.6, pandas 2.3.3, and Matplotlib 3.10.9.

## Evidence and limits

The analysis uses 17,905 one-second observations across 20 sessions from six mice. The adjusted moved-object contrast was positive in five of six mice (mean 0.345925 standardized units; exact two-sided sign-flip p = 0.0625). The nuisance-adjusted surprise and update predictors were strongly correlated (r = 0.989336). Neither provided detectable incremental predictive benefit on held-out mice beyond time since arena entry. This is a retrospective, model-dependent analysis and does not exclude other candidate computations or establish a hippocampal acetylcholine code.

All seven numerical/manifest files published here in `evidence/` are byte-identical to their archived counterparts. `SHA256SUMS.csv` retains their original checksums, and `verify_evidence.py` checks the resulting public subset. The original freeze manifest is retained verbatim after restoring the final hex digit of the dataset-lock SHA-256 dropped in the initial public export. No numerical results changed. The manifest it lists an additional `RUN_LOG.txt` whose local execution paths are not released. The omitted log's original checksum record is:

```text
RUN_LOG.txt,10679,b67ab7c87a38aad9e327555b2801fbc56d8299a8b7d3d25356a6bd342f8fec84
```

Verification of the public evidence subset is distinct from rerunning the analysis with the third-party data. The original frozen evidence is not changed.

## Robustness and replication-design follow-up

After rerunning the base validation into `outputs/moghadam`, use a fresh output
directory for the follow-up:

```sh
python -m real_data.moghadam.robustness.run --external-results outputs/moghadam --output outputs/moghadam-robustness
python real_data/moghadam/verify_robustness_evidence.py
```

The [frozen robust-analysis outputs](robustness_evidence/README.md) include
leave-one-mouse-out, specification sensitivity, timing controls, and prospective
power calculations. The four original input checksum records are preserved in
`robustness_evidence/INPUT_SHA256SUMS.csv`. The session-level input is regenerated
by the base validation, not redistributed. The original robustness checksum
inventory is retained verbatim; its local-path execution log is not included.
