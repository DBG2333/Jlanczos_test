#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def _sort_eigs(values):
    return sorted(values, key=lambda item: (-abs(item["imag"]), item["real"], item["imag"]))


def _within_tol(actual, expected, abs_tol, rel_tol):
    diff = abs(actual - expected)
    if diff <= abs_tol:
        return True, diff
    scale = max(1.0, abs(expected))
    return diff <= rel_tol * scale, diff


def _generic_smoke_checks(parsed, compare_cfg):
    checks = []

    nconv_min = compare_cfg.get("check_nconv_min")
    if nconv_min is not None:
        ok = parsed.get("nconv") is not None and int(parsed["nconv"]) >= int(nconv_min)
        checks.append({"name": "nconv_min", "pass": ok, "expected_min": int(nconv_min), "actual": parsed.get("nconv")})

    iterations_min = compare_cfg.get("check_iterations_min")
    if iterations_min is not None:
        ok = parsed.get("iterations") is not None and int(parsed["iterations"]) >= int(iterations_min)
        checks.append({"name": "iterations_min", "pass": ok, "expected_min": int(iterations_min), "actual": parsed.get("iterations")})

    history = parsed.get("nconv_history") or []
    increase_min = compare_cfg.get("check_nconv_increase_min")
    if increase_min is not None:
        increases = sum(1 for before, after in zip(history, history[1:]) if after > before)
        ok = increases >= int(increase_min)
        checks.append({"name": "nconv_increase_min", "pass": ok, "expected_min": int(increase_min), "actual": increases})

    total_growth_min = compare_cfg.get("check_nconv_total_growth_min")
    if total_growth_min is not None:
        actual_growth = history[-1] - history[0] if history else None
        ok = actual_growth is not None and actual_growth >= int(total_growth_min)
        checks.append({"name": "nconv_total_growth_min", "pass": ok, "expected_min": int(total_growth_min), "actual": actual_growth})

    restart_history = parsed.get("jlanczos_restart_history") or []
    restart_min = compare_cfg.get("check_restart_min")
    if restart_min is not None:
        actual = len(restart_history)
        ok = actual >= int(restart_min)
        checks.append({"name": "restart_min", "pass": ok, "expected_min": int(restart_min), "actual": actual})

    fallback_min = compare_cfg.get("check_restart_fallback_min")
    if fallback_min is not None:
        actual = sum(1 for item in restart_history if item.get("rotated") or item.get("random"))
        ok = actual >= int(fallback_min)
        checks.append({"name": "restart_fallback_min", "pass": ok, "expected_min": int(fallback_min), "actual": actual})

    restart_cos_max = compare_cfg.get("check_restart_abs_cos_max")
    if restart_cos_max is not None:
        values = [float(item["abs_cos_prev"]) for item in restart_history if float(item.get("abs_cos_prev", -1.0)) >= 0.0]
        actual = max(values) if values else None
        ok = actual is not None and actual <= float(restart_cos_max)
        checks.append({"name": "restart_abs_cos_max", "pass": ok, "expected_max": float(restart_cos_max), "actual": actual})

    return checks


def _compare_ghiep_pairs(parsed, ref_data, compare_cfg):
    abs_tol = float(compare_cfg.get("eig_abs_tol", 1e-8))
    rel_tol = float(compare_cfg.get("eig_rel_tol", 1e-8))
    compare_first_pairs = int(compare_cfg.get("compare_first_pairs", 1))
    compare_count = compare_first_pairs * 2
    checks = []
    pair_results = []

    actual = _sort_eigs(parsed.get("ritz_values", []))
    reference = _sort_eigs(ref_data.get("eigenpairs", []))

    nconv_min = compare_cfg.get("check_nconv_min")
    if nconv_min is not None:
        ok = parsed.get("nconv") is not None and int(parsed["nconv"]) >= int(nconv_min)
        checks.append({"name": "nconv_min", "pass": ok, "expected_min": int(nconv_min), "actual": parsed.get("nconv")})

    b_orth_max = compare_cfg.get("check_b_orth_max")
    if b_orth_max is not None and "b_orth_err" in parsed:
        actual_orth = float(parsed["b_orth_err"])
        ok = actual_orth <= float(b_orth_max)
        checks.append({"name": "b_orth_max", "pass": ok, "expected_max": float(b_orth_max), "actual": actual_orth})

    residual_max = compare_cfg.get("residual_max")
    if residual_max is not None:
        residual_entries = actual[:compare_count]
        missing_residual = any("residual" not in entry for entry in residual_entries)
        if missing_residual:
            checks.append({"name": "residual_max", "pass": True, "skipped": True})
        else:
            actual_max = max(entry["residual"] for entry in residual_entries) if residual_entries else 0.0
            ok = actual_max <= float(residual_max)
            checks.append({"name": "residual_max", "pass": ok, "expected_max": float(residual_max), "actual": actual_max})

    if len(actual) < compare_count or len(reference) < compare_count:
        checks.append(
            {
                "name": "eigenpair_count",
                "pass": False,
                "expected_min": compare_count,
                "actual_count": min(len(actual), len(reference)),
            }
        )
        return {"status": "fail", "mode": "ghiep_pairs", "checks": checks, "pair_results": pair_results}

    def compare_one(actual_item, ref_item, index):
        real_ok, real_err = _within_tol(actual_item["real"], ref_item["real"], abs_tol, rel_tol)
        imag_ok, imag_err = _within_tol(actual_item["imag"], ref_item["imag"], abs_tol, rel_tol)
        item_ok = real_ok and imag_ok
        result = {
            "index": index,
            "pass": item_ok,
            "actual": {"real": actual_item["real"], "imag": actual_item["imag"]},
            "expected": {"real": ref_item["real"], "imag": ref_item["imag"]},
            "real_abs_error": real_err,
            "imag_abs_error": imag_err,
            "residual": actual_item.get("residual"),
            "error": actual_item.get("error"),
        }
        return item_ok, result, real_err + imag_err

    success = True
    for pair_idx in range(compare_first_pairs):
        actual_pair = actual[2 * pair_idx : 2 * pair_idx + 2]
        ref_pair = reference[2 * pair_idx : 2 * pair_idx + 2]
        direct = [compare_one(actual_pair[0], ref_pair[0], 2 * pair_idx), compare_one(actual_pair[1], ref_pair[1], 2 * pair_idx + 1)]
        swapped = [compare_one(actual_pair[0], ref_pair[1], 2 * pair_idx), compare_one(actual_pair[1], ref_pair[0], 2 * pair_idx + 1)]

        direct_pass = sum(1 for item in direct if item[0])
        swapped_pass = sum(1 for item in swapped if item[0])
        direct_score = sum(item[2] for item in direct)
        swapped_score = sum(item[2] for item in swapped)

        chosen = direct
        if swapped_pass > direct_pass or (swapped_pass == direct_pass and swapped_score < direct_score):
            chosen = swapped

        for item_ok, result, _score in chosen:
            success = success and item_ok
            pair_results.append(result)

    success = success and all(check["pass"] for check in checks)
    return {"status": "pass" if success else "fail", "mode": "ghiep_pairs", "checks": checks, "pair_results": pair_results}


def _compare_ordered_eigs(parsed, ref_data, compare_cfg):
    abs_tol = float(compare_cfg.get("eig_abs_tol", 1e-8))
    rel_tol = float(compare_cfg.get("eig_rel_tol", 1e-8))
    compare_first = int(compare_cfg.get("compare_first", 1))
    checks = []
    item_results = []

    actual = parsed.get("ritz_values", [])
    reference = ref_data.get("eigenpairs", [])

    nconv_min = compare_cfg.get("check_nconv_min")
    if nconv_min is not None:
        ok = parsed.get("nconv") is not None and int(parsed["nconv"]) >= int(nconv_min)
        checks.append({"name": "nconv_min", "pass": ok, "expected_min": int(nconv_min), "actual": parsed.get("nconv")})

    error_max = compare_cfg.get("error_max")
    if error_max is not None:
        error_entries = actual[:compare_first]
        missing_error = any("error" not in entry for entry in error_entries)
        if missing_error:
            checks.append({"name": "error_max", "pass": True, "skipped": True})
        else:
            actual_max = max(entry["error"] for entry in error_entries) if error_entries else 0.0
            ok = actual_max <= float(error_max)
            checks.append({"name": "error_max", "pass": ok, "expected_max": float(error_max), "actual": actual_max})

    if len(actual) < compare_first or len(reference) < compare_first:
        checks.append(
            {
                "name": "eigenpair_count",
                "pass": False,
                "expected_min": compare_first,
                "actual_count": min(len(actual), len(reference)),
            }
        )
        return {"status": "fail", "mode": "ordered_eigs", "checks": checks, "item_results": item_results}

    success = True
    for idx in range(compare_first):
        actual_item = actual[idx]
        ref_item = reference[idx]
        real_ok, real_err = _within_tol(actual_item["real"], ref_item["real"], abs_tol, rel_tol)
        imag_ok, imag_err = _within_tol(actual_item["imag"], ref_item["imag"], abs_tol, rel_tol)
        item_ok = real_ok and imag_ok
        success = success and item_ok
        item_results.append(
            {
                "index": idx,
                "pass": item_ok,
                "actual": {"real": actual_item["real"], "imag": actual_item["imag"]},
                "expected": {"real": ref_item["real"], "imag": ref_item["imag"]},
                "real_abs_error": real_err,
                "imag_abs_error": imag_err,
                "error": actual_item.get("error"),
            }
        )

    success = success and all(check["pass"] for check in checks)
    return {"status": "pass" if success else "fail", "mode": "ordered_eigs", "checks": checks, "item_results": item_results}


def compare_results(parsed, ref_data, params):
    compare_cfg = params.get("compare", {})
    mode = compare_cfg.get("mode", "ghiep_pairs")
    if mode == "smoke":
        checks = _generic_smoke_checks(parsed, compare_cfg)
        success = all(check["pass"] for check in checks)
        return {"status": "pass" if success else "fail", "mode": "smoke", "checks": checks}
    if mode == "ghiep_pairs":
        return _compare_ghiep_pairs(parsed, ref_data, compare_cfg)
    if mode == "ordered_eigs":
        return _compare_ordered_eigs(parsed, ref_data, compare_cfg)
    raise ValueError(f"Unsupported compare mode: {mode}")


def main():
    parser = argparse.ArgumentParser(description="Compare parsed solver output against a case reference.")
    parser.add_argument("--parsed", required=True, help="Path to parsed JSON")
    parser.add_argument("--ref", required=True, help="Path to reference JSON")
    parser.add_argument("--params", required=True, help="Path to case parameters JSON")
    parser.add_argument("--out", required=True, help="Path to comparison JSON output")
    args = parser.parse_args()

    parsed = json.loads(Path(args.parsed).read_text(encoding="utf-8"))
    ref_data = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    params = json.loads(Path(args.params).read_text(encoding="utf-8"))
    result = compare_results(parsed, ref_data, params)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
