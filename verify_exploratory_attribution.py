#!/usr/bin/env python3
"""Exploratory re-reading of the archived learning-task decisions and distances.

Status: post hoc and descriptive. It was added after every result in the
manuscript was known, reruns no simulation, and changes no frozen output or
prespecified comparison. It asks two questions of the archived
learning-information capsule:

1. How often did the archived selected-label decisions attribute each pure
   generator correctly if the label only had to exclude zero response and the
   five other pure candidates, instead of all 21 declared competing classes?
2. What do the archived competitor distances imply for other signal
   amplitudes and for that smaller competitor family?

Default run (standard library only): checks the committed summary against the
frozen evidence copy in evidence/, re-renders the generated table rows from
it, and checks the manuscript wiring. It does not need the capsule.

With --capsule PATH (NumPy and SciPy): recomputes the summary from the
hash-verified archived chunks and compares it with the committed one. PATH is
the capsule directory that holds MANIFEST.json and outputs/. Add
--write-generated only for an intentional update of the generated files.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "generated/exploratory_attribution_summary.json"
ROWS = ROOT / "generated/exploratory_attribution_rows.tex"
EVIDENCE = ROOT / "evidence/learning_information_summary.json"
PROVENANCE = ROOT / "evidence/PROVENANCE.json"

CODES = ("I", "S", "G", "U", "K", "R")
PAIRS = tuple(combinations(range(6), 2))
# Archived class order: six pure rays, 15 lexicographic pair cones, origin.
CLASS_NAMES = (tuple(f"pure_{c}" for c in CODES)
               + tuple(f"mixture_{CODES[i]}_{CODES[j]}" for i, j in PAIRS) + ("origin",))
ORIGIN = 21
ALL_MASK = (1 << 22) - 1
PURE_MASK = sum(1 << k for k in range(6)) | (1 << ORIGIN)
PURE_CLASSES = tuple(range(6)) + (ORIGIN,)
# Archived generator order: six unit-pure cases, origin, then 135 diagnostic
# mixtures looping over pairs, fractions and amplitudes in this order.
FRACTIONS = (0.25, 0.5, 0.75)
MIX_AMPLITUDES = (0.5, 1.0, 2.0)
ARMS = (("m2880_e1_retain_i3_filtered", "One continuous"),
        ("m2880_e4_fresh_i3_filtered", "Four fresh"),
        ("m2880_e4_retain_i3_filtered", "Four retained"),
        ("m2880_e8_fresh_i3_filtered", "Eight fresh"),
        ("m2880_e8_retain_i3_filtered", "Eight retained"))
CONFIRMATIONS = (("p1_t240_filtered", 240), ("p1_t960_filtered", 960), ("p1_t3840_filtered", 3840))
PRIMARY = "p1_t960_filtered"
METHODS = ("split_validate", "selective_validate")
AMPLITUDES = (1, 2, 5, 10, 15, 20)
LEVELS = (0.5, 0.8)
ALPHA, GATE = 0.05, 0.95
HISTORIES, MIXTURE_HISTORIES = 10_000, 1_000
RULES = (("declared", "Declared"), ("pure_only", "Pure only"))
SCOPE = ("Exploratory post hoc re-reading of archived learning-information decisions and "
         "distances. No simulation is rerun, no prespecified result changes, and no "
         "simultaneous uncertainty statement is made.")


def mixture_key(fraction: float, amplitude: float) -> str:
    return f"w{fraction:g}_a{amplitude:g}"


# ----------------------------------------------------------------- capsule
def recompute(capsule: Path) -> dict:
    """Rebuild the summary from hash-verified archived chunks (read-only)."""
    import numpy as np
    from scipy.optimize import brentq
    from scipy.stats import norm

    zcrit = float(norm.ppf(1 - ALPHA))
    manifest_bytes = (capsule / "MANIFEST.json").read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    recorded = {r["capsule"]: r["sha256"] for r in
                json.loads(PROVENANCE.read_text(encoding="utf-8"))["source_manifest_hashes"]}
    if manifest_sha != recorded["learning_information"]:
        raise SystemExit("Capsule MANIFEST.json does not match evidence/PROVENANCE.json")
    hashes = {f["path"]: f["sha256"] for f in json.loads(manifest_bytes)["files"]}
    used: list[str] = []

    def load(prefix: str, keys: tuple[str, ...]) -> dict:
        names = sorted(p for p in hashes
                       if p.startswith(f"outputs/{prefix}_h") and p.endswith(".npz"))
        if len(names) != 100:
            raise SystemExit(f"Expected 100 archived chunks for {prefix}, found {len(names)}")
        parts: dict[str, list] = {k: [] for k in keys + ("history_indices",)}
        for name in names:
            data = (capsule / name).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != hashes[name]:
                raise SystemExit(f"SHA-256 mismatch against the capsule manifest: {name}")
            used.append(f"{name} {digest}")
            with np.load(io.BytesIO(data), allow_pickle=False) as chunk:
                for k in parts:
                    parts[k].append(chunk[k])
        out = {k: np.concatenate(v, axis=1 if v[0].ndim == 3 and v[0].shape[0] == 2 else 0)
               for k, v in parts.items()}
        if not np.array_equal(out["history_indices"], np.arange(HISTORIES)):
            raise SystemExit(f"Archived history indices are not 0..{HISTORIES - 1} for {prefix}")
        return out

    def distances(d: dict) -> tuple:
        """Nearest archived witness per target: all 21 competitors, and pure ones only."""
        if d["bound_fallback"].any() or not d["rank_resolved"].all():
            raise SystemExit("Unresolved archived geometry; this re-reading does not cover it")
        dist = np.sqrt(d["dist2"])                      # (history, target, class); own ray is inf
        everything, pure = dist.min(axis=2), dist[:, :, PURE_CLASSES].min(axis=2)
        saved = GATE * norm.cdf(everything - zcrit)
        if not np.allclose(saved, d["conditional_upper"], rtol=0, atol=1e-12):
            raise SystemExit("Archived conditional bounds are not reproduced from archived distances")
        if not (np.isfinite(pure).all() and (pure >= everything).all()):
            raise SystemExit("Pure-competitor distances are not finite upper bounds on the nearest distance")
        return dist, everything, pure

    def bound(distance, amplitude: float = 1.0) -> list:
        # Each class is a cone, so the witness scaled by the amplitude stays admissible
        # and its distance scales linearly: a valid Neyman-Pearson bound at that amplitude.
        return [round(float(v), 10) for v in GATE * norm.cdf(amplitude * distance - zcrit).mean(axis=0)]

    bound_keys = ("dist2", "conditional_upper", "bound_fallback", "rank_resolved")
    arms = []
    for name, label in ARMS:
        d = load(f"evaluation_{name}", bound_keys + (
            "available", "gate", "gated", "ungated", "selected", "rejected", "adequacy",
            "separable", "numerical_abstention"))
        _, everything, pure = distances(d)
        available, gate = d["available"], d["gate"]
        if not (np.array_equal(available[:, :7].sum(axis=0), np.full(7, HISTORIES))
                and np.array_equal(available[:, 7:].sum(axis=0), np.full(135, MIXTURE_HISTORIES))
                and available[:MIXTURE_HISTORIES, 7:].all()):
            raise SystemExit("Unexpected archived generator availability")
        methods = []
        for mi, method in enumerate(METHODS):
            label_ = d["selected"][mi].astype(np.int64)                 # -1 none, -128 not evaluated
            valid = available & (label_ >= 0)
            bit = np.left_shift(1, np.where(valid, label_, 0))
            core = valid & d["adequacy"][mi] & d["separable"][mi] & ~d["numerical_abstention"][mi]
            rejected = d["rejected"][mi].astype(np.int64)
            declared = core & (rejected == (ALL_MASK ^ bit))
            pure_required = PURE_MASK & ~bit
            pure_only = core & ((rejected & pure_required) == pure_required)
            # The declared rule must reproduce every archived decision exactly.
            for saved, mask in ((d["ungated"][mi], declared), (d["gated"][mi], declared & gate)):
                if not np.array_equal(np.where(mask, label_, -1)[available], saved[available]):
                    raise SystemExit(f"Archived {method} decisions are not reproduced for {name}")
            certified = {"declared": declared & gate, "pure_only": pure_only & gate}
            entry = {"name": method,
                     "selection_correct_counts": [int((label_[:, j] == j).sum()) for j in range(6)]}
            for rule, mask in certified.items():
                entry[f"{rule}_correct_counts"] = [int((mask[:, j] & (label_[:, j] == j)).sum())
                                                   for j in range(6)]
            # Labels issued under each pure generator and under zero response:
            # columns are no label, then I, S, G, U, K, R.
            shown = np.where(certified["pure_only"], label_, -1)
            entry["pure_only_label_histograms"] = [
                [int(v) for v in np.bincount(shown[:, g] + 1, minlength=7)] for g in range(7)]
            entry["mixtures_labelled_pure"] = {}
            for rule, mask in certified.items():
                any_label = mask[:MIXTURE_HISTORIES, 7:].sum(axis=0).reshape(15, 3, 3)
                entry["mixtures_labelled_pure"][rule] = {
                    mixture_key(w, a): [int(v) for v in np.sort(any_label[:, wi, ai])[[0, 7, 14]]]
                    for wi, w in enumerate(FRACTIONS) for ai, a in enumerate(MIX_AMPLITUDES)}
            methods.append(entry)
        arms.append({"name": name, "label": label,
                     "gate_counts": [int(v) for v in gate[:, :7].sum(axis=0)],
                     "mean_bound_declared": bound(everything),
                     "mean_bound_pure_only": bound(pure), "methods": methods})

    confirmations, amplitude, geometry = [], {}, {}
    for name, trials in CONFIRMATIONS:
        d = load(f"confirmation_{name}", bound_keys + (
            "B", "projected_energy", "closest_class", "witness_coef"))
        dist, everything, pure = distances(d)
        norms = np.linalg.norm(d["B"], axis=1)          # projected unit-amplitude signal norms
        if not np.allclose(norms ** 2, d["projected_energy"], rtol=1e-9, atol=1e-9):
            raise SystemExit("Archived projected energies are not the squared column norms of B")
        confirmations.append({
            "name": name, "trials": trials, "mean_bound_declared": bound(everything),
            "mean_bound_pure_only": bound(pure),
            "median_signal_norm": [round(float(v), 10) for v in np.median(norms, axis=0)],
            "detection_bound_against_zero": [
                round(float(v), 10) for v in norm.cdf(norms - zcrit).mean(axis=0)]})
        if name != PRIMARY:
            continue
        sweep = [bound(everything, a) for a in AMPLITUDES]
        worst = lambda a: float(min(GATE * norm.cdf(a * everything - zcrit).mean(axis=0)))
        amplitude = {"configuration": name, "amplitudes": list(AMPLITUDES),
                     "mean_bound_declared": sweep,
                     "worst_target_reaches": {f"{level:g}": round(brentq(
                         lambda a: worst(a) - level, 1, 100, xtol=1e-12), 6) for level in LEVELS}}
        targets = []
        for j, code in enumerate(CODES):
            classes, counts = np.unique(d["closest_class"][:, j], return_counts=True)
            cls = int(classes[counts.argmax()])
            rows = d["closest_class"][:, j] == cls
            parts = np.abs(d["witness_coef"][rows, j, cls, :]) * norms[rows]
            targets.append({
                "code": code, "limiting_class": CLASS_NAMES[cls],
                "limiting_class_fraction": round(float(counts.max() / HISTORIES), 10),
                "median_distance": round(float(np.median(everything[:, j])), 10),
                "median_other_to_target_norm_ratio": round(float(np.median(
                    (parts.sum(axis=1) - parts[:, j]) / parts[:, j])), 10),
                "nearest_pure_class": CLASS_NAMES[PURE_CLASSES[int(np.bincount(
                    dist[:, j][:, PURE_CLASSES].argmin(axis=1), minlength=7).argmax())]],
                "median_pure_distance": round(float(np.median(pure[:, j])), 10)})
        geometry = {"configuration": name, "targets": targets}

    return {
        "scope": SCOPE,
        "source": {"capsule": "learning_information", "manifest_sha256": manifest_sha,
                   "chunk_files": len(used),
                   "chunk_digest_sha256": hashlib.sha256("\n".join(sorted(used)).encode()).hexdigest(),
                   "histories_per_configuration": HISTORIES,
                   "histories_per_diagnostic_mixture": MIXTURE_HISTORIES},
        "rules": {
            "declared": "The archived certificate: the selected label rejects all 21 competing classes.",
            "pure_only": "The selected label rejects zero response and the five other pure "
                         "candidates; the 15 mixture classes are not required."},
        "units": {"counts": "recordings after the independent residual gate",
                  "bounds": "mean Neyman-Pearson bound over histories, gate included, no Monte Carlo allowance",
                  "mixtures_labelled_pure": "[minimum, median, maximum] count over the 15 pairs"},
        "codes": list(CODES), "arms": arms, "confirmations": confirmations,
        "amplitude": amplitude, "geometry": geometry}


# ------------------------------------------------------------ presentation
def dumps(value, indent: int = 0) -> str:
    """JSON with one line per leaf list, so the committed summary stays readable."""
    pad = "  " * indent
    if isinstance(value, dict):
        body = ",\n".join(f"{pad}  {json.dumps(k)}: {dumps(v, indent + 1)}" for k, v in value.items())
        return "{\n" + body + "\n" + pad + "}"
    if isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value):
        return "[\n" + ",\n".join(f"{pad}  {dumps(v, indent + 1)}" for v in value) + "\n" + pad + "]"
    return json.dumps(value)


def load_summary() -> dict:
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def selective(arm: dict) -> dict:
    return next(m for m in arm["methods"] if m["name"] == "selective_validate")


def percent(values: list, digits: int = 1) -> list:
    return [f"{100 * v:.{digits}f}" for v in values]


def render_rows(summary: dict) -> str:
    n = summary["source"]["histories_per_configuration"]
    n_mix = summary["source"]["histories_per_diagnostic_mixture"]
    lines = ["% Generated by verify_exploratory_attribution.py from archived outputs;",
             "% exploratory re-reading, not a prespecified result. Do not edit by hand.",
             r"\newcommand{\ExploratoryAttributionRows}{%"]
    for index, arm in enumerate(summary["arms"]):
        method = selective(arm)
        for rule, label in RULES:
            _, median, largest = method["mixtures_labelled_pure"][rule][mixture_key(0.5, 1.0)]
            cells = " & ".join(f"{100 * c / n:.2f}" for c in method[f"{rule}_correct_counts"])
            lines.append(f"{arm['label'] if rule == 'declared' else ''} & {label} & {cells} & "
                         f"{100 * median / n_mix:.1f} / {100 * largest / n_mix:.1f}" + r"\\")
        if index + 1 < len(summary["arms"]):
            lines.append(r"\addlinespace")
    lines += ["}", r"\newcommand{\ExploratoryBoundRows}{%"]

    def bound_row(trials: int, amplitude: int, label: str, values: list) -> str:
        return (f"{trials:,}".replace(",", "{,}") + f" & {amplitude} & {label} & "
                + " & ".join(percent(values)) + f" & {100 * min(values):.1f}" + r"\\")

    for item in summary["confirmations"]:
        for rule, label in RULES:
            lines.append(bound_row(item["trials"], 1, label, item[f"mean_bound_{rule}"]))
    lines.append(r"\addlinespace")
    primary_trials = dict(CONFIRMATIONS)[summary["amplitude"]["configuration"]]
    for a, values in zip(summary["amplitude"]["amplitudes"], summary["amplitude"]["mean_bound_declared"]):
        if a != 1:                                   # amplitude 1 is the unit-amplitude row above
            lines.append(bound_row(primary_trials, a, "Declared", values))
    return "\n".join(lines + ["}"]) + "\n"


def wrong_label_counts(method: dict) -> tuple:
    """Largest count of any wrong label under a pure generator, and of any label under zero."""
    rows = method["pure_only_label_histograms"]
    return max(sum(row[1:]) - row[g + 1] for g, row in enumerate(rows[:6])), sum(rows[6][1:])


def quoted_numbers(summary: dict) -> list:
    """Every number the appendix prose quotes, formatted as it must appear there."""
    n = summary["source"]["histories_per_configuration"]
    n_mix = summary["source"]["histories_per_diagnostic_mixture"]
    methods = [selective(a) for a in summary["arms"]]
    one, four, eight = methods[0], methods[1], methods[3]
    quoted = [f"{100 * max(one['declared_correct_counts']) / n:.2f}",
              f"{100 * max(max(m['declared_correct_counts']) for m in methods) / n:.2f}"]
    quoted += [f"{100 * one['pure_only_correct_counts'][j] / n:.1f}" for j in (5, 1, 0, 2, 3, 4)]
    quoted += [f"{100 * m['pure_only_correct_counts'][j] / n:.1f}" for m in (four, eight) for j in (2, 3, 4)]
    quoted += [f"{100 * max(wrong_label_counts(m)[k] for m in methods) / n:.2f}" for k in (0, 1)]
    mixed = one["mixtures_labelled_pure"]
    quoted += [f"{100 * mixed['pure_only'][mixture_key(0.5, 1.0)][k] / n_mix:.1f}" for k in (1, 2)]
    quoted += [f"{100 * mixed['pure_only'][mixture_key(0.75, 2.0)][1] / n_mix:.1f}",
               f"{100 * max(v[2] for v in mixed['declared'].values()) / n_mix:.1f}"]
    primary = next(c for c in summary["confirmations"] if c["name"] == PRIMARY)
    quoted += [f"{v:.1f}" for v in primary["median_signal_norm"]]
    quoted += [f"{100 * primary['detection_bound_against_zero'][4]:.0f}"]
    strong = [summary["geometry"]["targets"][j] for j in (0, 1, 5)]
    quoted += [f"{int(1000 * min(t['limiting_class_fraction'] for t in strong)) / 10:.1f}"]
    quoted += [f"{100 * t['median_other_to_target_norm_ratio']:.1f}" for t in strong]
    quoted += [f"{summary['amplitude']['worst_target_reaches'][k]:.1f}" for k in ("0.5", "0.8")]
    first, last = summary["confirmations"][0], summary["confirmations"][-1]
    quoted += [f"{100 * c['mean_bound_pure_only'][j]:.1f}" for c in (first, last) for j in (0, 1)]
    return quoted


def compare(new, old, path: str = "summary") -> None:
    """Integers and text must agree exactly; floats to 1e-9."""
    if isinstance(new, dict) and isinstance(old, dict) and new.keys() == old.keys():
        for key in new:
            compare(new[key], old[key], f"{path}.{key}")
    elif isinstance(new, list) and isinstance(old, list) and len(new) == len(old):
        for index, (a, b) in enumerate(zip(new, old)):
            compare(a, b, f"{path}[{index}]")
    elif isinstance(new, float) and isinstance(old, float):
        if abs(new - old) > 1e-9:
            raise SystemExit(f"Recomputed value differs from the committed summary at {path}")
    elif type(new) is not type(old) or new != old:
        raise SystemExit(f"Recomputed value differs from the committed summary at {path}")


# -------------------------------------------------------------------- checks
class ExploratoryReadingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = load_summary()
        frozen = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        cls.frozen = {c["config"]["name"]: c for c in frozen["configurations"]}

    def test_declared_rule_reproduces_the_frozen_evidence_copy(self) -> None:
        for arm in self.summary["arms"]:
            frozen = self.frozen[arm["name"]]
            self.assertEqual(arm["gate_counts"], frozen["gate_counts"][:7])
            for mine, theirs in zip(arm["methods"], frozen["methods"]):
                self.assertEqual(mine["name"], theirs["name"])
                self.assertEqual(mine["declared_correct_counts"], theirs["correct_counts"])
                self.assertEqual(mine["selection_correct_counts"], theirs["selection_correct_counts"])
        for item in self.summary["arms"] + self.summary["confirmations"]:
            for mine, theirs in zip(item["mean_bound_declared"], self.frozen[item["name"]]["ceiling"]["mean"]):
                self.assertAlmostEqual(mine, theirs, delta=1e-9)

    def test_source_is_the_capsule_recorded_in_provenance(self) -> None:
        recorded = {r["capsule"]: r["sha256"] for r in
                    json.loads(PROVENANCE.read_text(encoding="utf-8"))["source_manifest_hashes"]}
        source = self.summary["source"]
        self.assertEqual(source["manifest_sha256"], recorded["learning_information"])
        self.assertEqual(source["chunk_files"], 100 * (len(ARMS) + len(CONFIRMATIONS)))
        self.assertEqual([a["name"] for a in self.summary["arms"]], [a for a, _ in ARMS])
        self.assertEqual(self.summary["scope"], SCOPE)

    def test_pure_only_rule_is_a_relaxation_with_small_error_counts(self) -> None:
        n = self.summary["source"]["histories_per_configuration"]
        for arm in self.summary["arms"]:
            for method in arm["methods"]:
                for j in range(6):
                    declared, pure = method["declared_correct_counts"][j], method["pure_only_correct_counts"][j]
                    self.assertLessEqual(declared, pure)
                    self.assertLessEqual(pure, min(method["selection_correct_counts"][j], arm["gate_counts"][j]))
                for g, row in enumerate(method["pure_only_label_histograms"]):
                    self.assertEqual(sum(row), n)
                    if g < 6:
                        self.assertEqual(row[g + 1], method["pure_only_correct_counts"][g])
                # Diagnostic only: the guarantee is the .05 core level times the .95 gate.
                self.assertLess(max(wrong_label_counts(method)) / n, ALPHA * GATE)
                for key, (low, median, high) in method["mixtures_labelled_pure"]["pure_only"].items():
                    declared = method["mixtures_labelled_pure"]["declared"][key]
                    self.assertTrue(0 <= low <= median <= high <= self.summary["source"]["histories_per_diagnostic_mixture"])
                    self.assertLessEqual(declared[2], high)

    def test_bounds_are_ordered(self) -> None:
        for item in self.summary["arms"] + self.summary["confirmations"]:
            for declared, pure in zip(item["mean_bound_declared"], item["mean_bound_pure_only"]):
                self.assertTrue(ALPHA * GATE <= declared <= pure <= GATE)
        sweep = self.summary["amplitude"]
        self.assertEqual(sweep["amplitudes"], list(AMPLITUDES))
        primary = next(c for c in self.summary["confirmations"] if c["name"] == PRIMARY)
        self.assertEqual(sweep["mean_bound_declared"][0], primary["mean_bound_declared"])
        for lower, higher in zip(sweep["mean_bound_declared"], sweep["mean_bound_declared"][1:]):
            self.assertTrue(all(a <= b <= GATE for a, b in zip(lower, higher)))
            self.assertLess(min(lower), min(higher))
        reach = sweep["worst_target_reaches"]
        self.assertTrue(1 < reach["0.5"] < reach["0.8"] < max(AMPLITUDES))

    def test_generated_rows_and_tex_inclusion(self) -> None:
        self.assertEqual(SUMMARY.read_text(encoding="utf-8"), dumps(self.summary) + "\n")
        self.assertEqual(ROWS.read_text(encoding="utf-8"), render_rows(self.summary))

    def test_qualitative_statements_in_the_appendix(self) -> None:
        one, four, four_kept, eight, eight_kept = (
            selective(a)["pure_only_correct_counts"] for a in self.summary["arms"])
        for j in (2, 3, 4):                          # gain, update, information gain
            self.assertTrue(one[j] < four[j] < eight[j])
            self.assertTrue(max(four_kept[j], eight_kept[j]) < one[j])
        for item in self.summary["confirmations"]:
            self.assertTrue(all(0.16 < item["mean_bound_pure_only"][j] < 0.23 for j in (2, 3, 4)))
        strong = [self.summary["geometry"]["targets"][j] for j in (0, 1, 5)]
        self.assertEqual([t["limiting_class"] for t in strong],
                         ["mixture_I_K", "mixture_S_K", "mixture_K_R"])
        norms = next(c for c in self.summary["confirmations"] if c["name"] == PRIMARY)["median_signal_norm"]
        self.assertGreater(min(norms[j] for j in (0, 1, 5)), 3 * max(norms[j] for j in (2, 3, 4)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capsule", type=Path,
                        help="learning_information capsule directory (MANIFEST.json and outputs/)")
    parser.add_argument("--write-generated", action="store_true")
    args = parser.parse_args()
    if args.capsule is not None:
        recomputed = json.loads(dumps(recompute(args.capsule)))
        if args.write_generated:
            SUMMARY.parent.mkdir(parents=True, exist_ok=True)
            SUMMARY.write_text(dumps(recomputed) + "\n", encoding="utf-8")
        else:
            compare(recomputed, load_summary())
            print("Recomputed summary matches the committed one.")
    if args.write_generated:
        ROWS.write_text(render_rows(load_summary()), encoding="utf-8")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ExploratoryReadingChecks))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
