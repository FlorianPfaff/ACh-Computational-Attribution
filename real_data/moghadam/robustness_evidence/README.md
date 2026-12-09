# Corrected Moghadam robustness and replication design

This freeze reruns the prespecified PR #3 robustness pipeline against the
corrected, checksum-locked real-data output generated at commit `5994310`, not
the earlier Actions artifact that used an incorrect absolute-time window.
`INPUT_SHA256SUMS.csv` binds every external input consumed by the pipeline.

The moved-minus-stationary direction is positive under all six leave-one-mouse-
out fits (minimum retained-five mean `0.253223`) and all 24 prespecified point
estimates. That is useful robustness of direction, not a license to select an
inferential convention: the exact mean sign-flip and exact Wilcoxon p-values are
both `0.0625`, the exact sign-test p-value is `0.21875`, and only the parametric
t test crosses 0.05 (`p=0.04571`). Timing controls are also inconclusive
(binary `p=0.84375`, surprise `p=0.4375`, update `p=0.25`).

Prospective two-sided t-test calibrations require 9/12 mice for 80%/90% power at
the observed standardized effect, 15/19 at the minimum leave-one-out effect, and
29/39 at half the observed effect. A method-of-moments design using the observed
within- and between-mouse variance gives 14/18 mice for one session per mouse and
9/12 for two sessions per mouse. These are planning numbers from a six-mouse
pilot, not population evidence and not permission to count sessions as animals.

The public evidence is restricted to compact aggregate and mouse-level derived
outputs. The ten-row session-effect input is recorded by size and SHA-256 but is
not redistributed; it can be regenerated from the locked public archive using
the base validation. Run `python real_data/moghadam/verify_robustness_evidence.py`
to verify the frozen output inventory and cross-file gates.
