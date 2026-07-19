#!/usr/bin/env python3

import argparse
import copy
import csv
from datetime import datetime
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from compare_case import compare_results
from parse_output import parse_log


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CASE_ROOT = SCRIPT_DIR / "case"
DEFAULT_LIST = SCRIPT_DIR / "test_case.txt"
RESULT_LOG = SCRIPT_DIR / "regression_result.log"
BUILD_ROOT = SCRIPT_DIR / "build"
BASELINE_METHOD = "krylovschur"
KRYLOV_VECTOR_METHODS = {
    "krylovschur",
    "jlanczos",
    "jlanczos_vec_repair",
    "jlanczos_mem",
    "jlanczos_semi",
    "bjlanczos",
}
JLANCZOS_FAMILY = {"jlanczos", "jlanczos_vec_repair", "jlanczos_mem", "jlanczos_semi", "bjlanczos"}
ANSI_RESET = "\033[0m"
ANSI_RED = "\033[31m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_BLUE = "\033[34m"
FLOAT_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"

OPTION_TAKES_VALUE = {
    "-n",
    "-mat_dir",
    "-nev",
    "-ncv",
    "-mpd",
    "-print_eigs",
    "-eps_type",
    "-eps_tol",
    "-eps_max_it",
    "-eigs_out",
    "-random_seed",
    "-stability_tol",
    "-st_type",
    "-st_shift",
    "-st_matmode",
    "-st_ksp_type",
    "-st_pc_type",
    "-st_pc_factor_mat_solver_type",
    "-eps_jlanczos_reorthog",
    "-eps_jlanczos_thick_keep",
    "-eps_jlanczos_restart_steps",
    "-eps_jlanczos_semi_reorthog",
    "-eps_jlanczos_semi_thick_keep",
    "-eps_krylovschur_reorthog",
    "-eps_krylovschur_thick_keep",
    "-eps_krylovschur_restart",
    "-eps_bjlanczos_reorthog",
    "-eps_bjlanczos_thick_keep",
    "-eps_bjlanczos_block_size",
    "-eps_bjlanczos_projected_block",
    "-eps_bjlanczos_block_stapply",
    "-eps_bjlanczos_projected_check_interval",
}
JLANCZOS_OPTIONS = {
    "-eps_jlanczos_reorthog",
    "-eps_jlanczos_thick_keep",
    "-eps_jlanczos_restart_steps",
    "-eps_jlanczos_restart_monitor",
}
JLANCZOS_SEMI_OPTIONS = {
    "-eps_jlanczos_semi_reorthog",
    "-eps_jlanczos_semi_thick_keep",
}
BJLANCZOS_OPTIONS = {
    "-eps_bjlanczos_reorthog",
    "-eps_bjlanczos_thick_keep",
    "-eps_bjlanczos_block_size",
    "-eps_bjlanczos_projected_block",
    "-eps_bjlanczos_block_stapply",
    "-eps_bjlanczos_projected_check_interval",
    "-eps_bjlanczos_restart_monitor",
    "-eps_bjlanczos_signature_monitor",
}
METHOD_SPECIFIC_OPTIONS = JLANCZOS_OPTIONS | JLANCZOS_SEMI_OPTIONS | BJLANCZOS_OPTIONS


def load_case_list(list_path):
    cases = []
    for raw_line in Path(list_path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cases.append(line)
    return cases


def resolve_placeholders(obj, mapping):
    if isinstance(obj, str):
        result = obj
        for key, value in mapping.items():
            result = result.replace("{" + key + "}", value)
        return result
    if isinstance(obj, list):
        return [resolve_placeholders(item, mapping) for item in obj]
    if isinstance(obj, dict):
        return {key: resolve_placeholders(value, mapping) for key, value in obj.items()}
    return obj


def colorize(text, color):
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"{color}{text}{ANSI_RESET}"


def fmt_field(value):
    return "-" if value is None else str(value)


def fmt_seconds(value):
    if value is None:
        return "-"
    try:
        return f"{float(value):.2f}s"
    except (TypeError, ValueError):
        return "-"


def safe_int(value):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_ratio(numerator, denominator):
    numerator = safe_float(numerator)
    denominator = safe_float(denominator)
    if numerator is None or denominator is None or denominator == 0.0:
        return None
    return numerator / denominator


def now_timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def default_env():
    env = os.environ.copy()
    env.setdefault("PETSC_DIR", "/home/slepc/Petsc_new/petsc")
    env.setdefault("PETSC_ARCH", "arch-real-cholmod")
    env.setdefault("SLEPC_DIR", str(PROJECT_ROOT.parent / "slepc"))
    return env


def option_present(args, option):
    return option in args


def remove_option(args, option):
    result = []
    index = 0
    while index < len(args):
        if args[index] == option:
            index += 2 if option in OPTION_TAKES_VALUE and index + 1 < len(args) else 1
            continue
        result.append(args[index])
        index += 1
    return result


def set_option(args, option, value=None):
    args = remove_option(args, option)
    args.append(option)
    if value is not None:
        args.append(str(value))
    return args


def remove_method_specific_options(args, keep_options):
    result = []
    index = 0
    while index < len(args):
        option = args[index]
        if option in METHOD_SPECIFIC_OPTIONS and option not in keep_options:
            index += 2 if option in OPTION_TAKES_VALUE and index + 1 < len(args) else 1
            continue
        result.append(option)
        index += 1
    return result


def add_default_option(args, option, value=None):
    if option_present(args, option):
        return args
    args.append(option)
    if value is not None:
        args.append(str(value))
    return args


def option_value(args, option):
    index = 0
    while index < len(args):
        if args[index] == option:
            if option in OPTION_TAKES_VALUE and index + 1 < len(args):
                return args[index + 1]
            return True
        index += 1
    return None


def option_int(args, option):
    return safe_int(option_value(args, option))


def target_solver_failure_status(params, parsed):
    """Validate solver identity, true residual, and requested restart checks."""
    expected = (
        params.get("eps_type")
        or params.get("method_variant")
        or option_value(params.get("args", []), "-eps_type")
    )
    requested = parsed.get("requested_eps_type")
    if expected is None:
        expected = requested
    if requested != expected or parsed.get("active_eps_type") != expected:
        return "FAIL_SOLVER_IDENTITY"
    case_args = params.get("args", [])
    if option_present(case_args, "-eps_true_residual"):
        tol_value = option_value(case_args, "-eps_tol")
        residual = parsed.get("max_true_residual")
        if tol_value is not None and (
            residual is None
            or not math.isfinite(residual)
            or residual > float(tol_value)
        ):
            return "FAIL_TRUE_RESIDUAL"
    if expected not in ("jlanczos_vec_repair", "bjlanczos"):
        return None
    compare_cfg = params.get("compare", {})
    nconv_min = compare_cfg.get("check_nconv_min")
    if expected == "bjlanczos" and nconv_min is not None:
        nconv = parsed.get("nconv")
        if nconv is None or int(nconv) < int(nconv_min):
            return "FAIL_NCONV_MIN"
    expect_block_stapply = compare_cfg.get("check_block_st_apply")
    if expected == "bjlanczos" and expect_block_stapply is not None:
        block_calls = int(parsed.get("block_st_apply_calls") or 0)
        block_rhs = int(parsed.get("block_st_apply_rhs_count") or 0)
        if expect_block_stapply and (block_calls <= 0 or block_rhs <= 0):
            return "FAIL_BLOCK_STAPPLY"
        if not expect_block_stapply and (block_calls != 0 or block_rhs != 0):
            return "FAIL_BLOCK_STAPPLY"
    if expected == "bjlanczos" and compare_cfg.get(
        "check_ritz_transform_rhs_zero", False
    ):
        ritz_rhs = parsed.get("ritz_transform_rhs_count")
        if ritz_rhs is None or int(ritz_rhs) != 0:
            return "FAIL_RITZ_TRANSFORM_RHS"
    if expected == "bjlanczos" and (
        int(parsed.get("bjlanczos_iteration_random_fill_count") or 0) != 0
        or int(parsed.get("bjlanczos_forbidden_random_fill_count") or 0) != 0
    ):
        return "FAIL_ITERATION_RANDOM_FILL"
    if expected == "bjlanczos" and compare_cfg.get("check_keep_basis_q", False):
        restart_count = int(parsed.get("bjlanczos_restart_count") or 0)
        q_keep_count = int(parsed.get("bjlanczos_keep_basis_q_count") or 0)
        if restart_count <= 0 or q_keep_count != restart_count:
            return "FAIL_KEEP_BASIS_Q"
    if expected == "bjlanczos" and compare_cfg.get(
        "check_block_residual_restart", False
    ):
        restart_count = int(parsed.get("bjlanczos_restart_count") or 0)
        tail_count = int(parsed.get("bjlanczos_tail_residual_restart_count") or 0)
        if restart_count <= 0 or tail_count != restart_count:
            return "FAIL_BLOCK_RESIDUAL_RESTART"
    signature_limit = compare_cfg.get("check_signature_max_offdiag")
    if expected == "bjlanczos" and signature_limit is not None:
        signature_error = parsed.get("bjlanczos_signature_max_offdiag")
        if (
            signature_error is None
            or not math.isfinite(signature_error)
            or signature_error > float(signature_limit)
        ):
            return "FAIL_B_ORTHOGONALITY"
    signature_sync_limit = compare_cfg.get("check_signature_max_ds_bv")
    if expected == "bjlanczos" and signature_sync_limit is not None:
        signature_sync = parsed.get("bjlanczos_signature_max_ds_bv")
        if (
            signature_sync is None
            or not math.isfinite(signature_sync)
            or signature_sync > float(signature_sync_limit)
        ):
            return "FAIL_SIGNATURE_SYNC"
    restart_min = int(compare_cfg.get("check_restart_count_min", 0))
    if restart_min and int(parsed.get("iterations") or 0) > 1:
        count_key = (
            "jlanczos_restart_count"
            if requested == "jlanczos_vec_repair"
            else "bjlanczos_restart_count"
        )
        if int(parsed.get(count_key) or 0) < restart_min:
            return "FAIL_RESTART_COUNT"
    if (
        requested == "bjlanczos"
        and parsed.get("projected_block", False)
        and compare_cfg.get("check_bjlanczos_residual_order", False)
        and not parsed.get("bjlanczos_residual_order_valid", False)
    ):
        return "FAIL_RESIDUAL_ORDER"
    return None


def strip_solver_specific_args(args):
    args = remove_option(args, "-eps_type")
    args = remove_option(args, "-eigs_out")
    return remove_method_specific_options(args, set())


def method_keep_options(method):
    if method in ("jlanczos", "jlanczos_vec_repair", "jlanczos_mem"):
        return JLANCZOS_OPTIONS
    if method == "jlanczos_semi":
        return JLANCZOS_SEMI_OPTIONS
    if method in ("bjlanczos", "bjlanczos_0717"):
        return BJLANCZOS_OPTIONS
    return set()


def apply_method_defaults(args, method):
    keep_options = method_keep_options(method)
    args = remove_method_specific_options(args, keep_options)
    args = set_option(args, "-eps_type", method)

    if method in ("jlanczos", "jlanczos_vec_repair", "jlanczos_mem"):
        args = add_default_option(args, "-eps_jlanczos_reorthog", "local")
        args = add_default_option(args, "-eps_jlanczos_thick_keep", "0.3")
    elif method == "jlanczos_semi":
        args = add_default_option(args, "-eps_jlanczos_semi_reorthog", "local")
        args = add_default_option(args, "-eps_jlanczos_semi_thick_keep", "0.3")
    elif method in ("bjlanczos", "bjlanczos_0717"):
        args = add_default_option(args, "-eps_bjlanczos_reorthog", "local")
        args = add_default_option(args, "-eps_bjlanczos_thick_keep", "0.0")
        args = add_default_option(args, "-eps_bjlanczos_block_size", "2")
        args = add_default_option(args, "-eps_bjlanczos_projected_block", "1")
        args = add_default_option(args, "-eps_bjlanczos_projected_check_interval", "0")

    return args


def merge_method_overrides(base_params, method_config):
    for key, value in method_config.items():
        if key in ("args", "eps_type"):
            continue
        if isinstance(base_params.get(key), dict) and isinstance(value, dict):
            merged = copy.deepcopy(base_params[key])
            merged.update(copy.deepcopy(value))
            base_params[key] = merged
        else:
            base_params[key] = copy.deepcopy(value)


def prepare_method_params(params, run_name, eps_type, method_output_dir, method_config=None):
    method_params = copy.deepcopy(params)
    method_params.pop("eps_types", None)
    if method_config:
        merge_method_overrides(method_params, method_config)
    method_params["run_name"] = run_name
    method_params["eps_type"] = eps_type
    method_params["method_variant"] = eps_type
    method_params["output_dir"] = str(method_output_dir)
    if method_config is None:
        args = list(method_params.get("args", []))
    else:
        args = strip_solver_specific_args(list(params.get("args", [])))
        args.extend(list(method_config.get("args", [])))
    args = apply_method_defaults(args, eps_type)
    args = set_option(args, "-eigs_out", str(method_output_dir / "eigs.csv"))
    method_params["args"] = args
    return method_params


def shared_st_factorization_enabled(params):
    execution = params.get("execution", {})
    if execution is None:
        return False
    if not isinstance(execution, dict):
        raise ValueError("parameters.json field 'execution' must be an object")
    value = execution.get("share_st_factorization", False)
    if not isinstance(value, bool):
        raise ValueError(
            "parameters.json field 'execution.share_st_factorization' must be boolean"
        )
    return value


def validate_shared_st_configuration(params, method_configs):
    if params.get("executable") != "jlanczos_direct":
        return "shared ST factorization currently requires executable 'jlanczos_direct'"
    if len(method_configs) < 2:
        return "shared ST factorization requires at least two eps_types entries"

    forbidden_overrides = {
        "build",
        "build_dir",
        "env",
        "executable",
        "matrix_dir",
        "mpi_args",
        "mpi_processes",
    }
    for run_name, _eps_type, config in method_configs:
        overridden = sorted(forbidden_overrides.intersection(config))
        if overridden:
            return (
                f"eps_types.{run_name} cannot override {', '.join(overridden)} "
                "when sharing ST"
            )
        method_args = normalize_command_args(config.get("args", []))
        method_st_options = [item for item in method_args if item.startswith("-st_")]
        if method_st_options:
            return (
                f"eps_types.{run_name}.args contains method-specific ST options: "
                + ", ".join(method_st_options)
            )
        non_eps_options = []
        index = 0
        while index < len(method_args):
            item = method_args[index]
            if item.startswith("-") and not item.startswith(
                ("-eps_", "-bv_", "-ds_", "-rg_")
            ):
                non_eps_options.append(item)
            index += 1
            if item in OPTION_TAKES_VALUE and index < len(method_args):
                index += 1
        if non_eps_options:
            return (
                f"eps_types.{run_name}.args contains process-wide options; move them "
                "to top-level args when sharing ST: " + ", ".join(non_eps_options)
            )

    case_args = normalize_command_args(params.get("args", []))
    st_type = option_value(case_args, "-st_type") or "shift"
    st_matmode = option_value(case_args, "-st_matmode") or "copy"
    st_ksp_type = option_value(case_args, "-st_ksp_type") or "preonly"
    st_pc_type = option_value(case_args, "-st_pc_type") or "lu"
    if st_type not in ("shift", "sinvert"):
        return "shared ST factorization supports only -st_type shift or sinvert"
    if st_matmode != "copy":
        return "shared ST factorization requires -st_matmode copy"
    if st_ksp_type != "preonly" or st_pc_type != "lu":
        return "shared ST factorization requires -st_ksp_type preonly and -st_pc_type lu"
    return None


def prefixed_eps_args(args, prefix):
    """Return EPS/BV/DS/RG options scoped to one EPS object."""
    result = []
    index = 0
    normalized = normalize_command_args(args)
    while index < len(normalized):
        item = normalized[index]
        if item == "-eigs_out":
            index += 2 if index + 1 < len(normalized) else 1
            continue
        if item.startswith(("-eps_", "-bv_", "-ds_", "-rg_")):
            result.append(f"-{prefix}{item[1:]}")
        else:
            index += 1
            continue
        index += 1
        if item in OPTION_TAKES_VALUE and index < len(normalized):
            result.append(normalized[index])
            index += 1
    return result


def strip_eps_object_args(args):
    """Remove options that must be scoped to an individual EPS object."""
    result = []
    index = 0
    normalized = normalize_command_args(args)
    while index < len(normalized):
        item = normalized[index]
        if item.startswith(("-eps_", "-bv_", "-ds_", "-rg_")):
            index += 1
            if item in OPTION_TAKES_VALUE and index < len(normalized):
                index += 1
            continue
        result.append(item)
        index += 1
    return result


def build_shared_st_batch_args(params, prepared_methods):
    args = strip_eps_object_args(list(params.get("args", [])))
    args = remove_option(args, "-eigs_out")
    args = set_option(args, "-shared_st_batch", "1")
    args = set_option(args, "-batch_run_count", len(prepared_methods))
    for index, (run_name, eps_type, method_params) in enumerate(prepared_methods):
        prefix = f"run{index}_"
        args.extend(
            [
                f"-batch_run_{index}_name",
                run_name,
                f"-batch_run_{index}_eps_type",
                eps_type,
                f"-batch_run_{index}_eigs_out",
                str(Path(method_params["output_dir"]) / "eigs.csv"),
            ]
        )
        args.extend(prefixed_eps_args(method_params["args"], prefix))
    return normalize_command_args(args)


def extract_method_config_metrics(args):
    metrics = {}
    for option, key in (
        ("-nev", "nev"),
        ("-ncv", "ncv"),
        ("-mpd", "mpd"),
        ("-eps_bjlanczos_block_size", "block_size"),
    ):
        value = option_int(args, option)
        if value is not None:
            metrics[key] = value
    return metrics


def extract_run_metrics(log_path):
    metrics = {}
    if not Path(log_path).exists():
        return metrics
    log_text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    start_match = re.search(r"^START_TS:\s*(.+)$", log_text, re.MULTILINE)
    end_match = re.search(r"^END_TS:\s*(.+)$", log_text, re.MULTILINE)
    if start_match and end_match:
        try:
            start_time = datetime.strptime(start_match.group(1).strip(), "%Y-%m-%d %H:%M:%S")
            end_time = datetime.strptime(end_match.group(1).strip(), "%Y-%m-%d %H:%M:%S")
            metrics["run_wall_time_sec"] = max(0.0, (end_time - start_time).total_seconds())
        except ValueError:
            pass
    setup_match = re.search(r"EPSSetUp duration:\s*({})".format(FLOAT_RE), log_text)
    if setup_match:
        metrics["epssetup_seconds"] = float(setup_match.group(1))
    iteration_match = re.search(r"EPS iteration duration:\s*({})".format(FLOAT_RE), log_text)
    if iteration_match:
        metrics["eps_iteration_seconds"] = float(iteration_match.group(1))
    solve_match = re.search(r"EPSSolve duration:\s*({})".format(FLOAT_RE), log_text)
    if solve_match:
        metrics["epssolve_seconds"] = float(solve_match.group(1))
        metrics.setdefault("eps_iteration_seconds", metrics["epssolve_seconds"])
    problem_match = re.search(r"problem type:\s*([A-Z_]+)", log_text)
    if problem_match:
        metrics["problem_type"] = problem_match.group(1)
    requested_match = re.search(r"requested eps_type:\s*(\S+)", log_text)
    if requested_match:
        metrics["requested_eps_type"] = requested_match.group(1)
    active_match = re.search(r"active eps_type:\s*(\S+)", log_text)
    if active_match:
        metrics["active_eps_type"] = active_match.group(1)
    true_residual_match = re.search(
        r"TRUE_RESIDUAL summary\s+nconv=(\d+)\s+max_abs=({0})\s+max_rel=({0})(?:\s+max_backward=({0}))?".format(FLOAT_RE),
        log_text,
    )
    if true_residual_match:
        metrics["max_true_abs_residual"] = float(true_residual_match.group(2))
        metrics["max_true_residual"] = float(true_residual_match.group(3))
        if true_residual_match.group(4) is not None:
            metrics["max_backward_residual"] = float(true_residual_match.group(4))
        metrics["max_true_residual_source"] = "TRUE_RESIDUAL summary"
    else:
        bjlanczos_true_residual = re.search(
            r"bjlanczos_final_true_residual\s+nconv=\d+\s+max_relative=({0})\s+tol=({0})".format(FLOAT_RE),
            log_text,
        )
        if bjlanczos_true_residual:
            metrics["max_true_residual"] = float(bjlanczos_true_residual.group(1))
            metrics["max_true_residual_source"] = "bjlanczos_final_true_residual"
    mem_matches = list(
        re.finditer(
            r"rss_current=({0})\s+MiB\s+rss_max=({0})\s+MiB\s+petsc_malloc=({0})\s+MiB".format(FLOAT_RE),
            log_text,
        )
    )
    if mem_matches:
        rss_values = []
        petsc_values = []
        for match in mem_matches:
            rss_values.extend([float(match.group(1)), float(match.group(2))])
            petsc_values.append(float(match.group(3)))
        metrics["memory_rss_peak_mib"] = max(rss_values)
        metrics["memory_petsc_malloc_peak_mib"] = max(petsc_values)
    projected_header = re.search(
        r"bjlanczos_projected_block seed_dim=(\d+)\s+block_size=(\d+)\s+max_basis=(\d+)",
        log_text,
    )
    if projected_header:
        metrics["projected_block"] = True
        metrics["projected_seed_dim"] = int(projected_header.group(1))
        metrics["block_size"] = int(projected_header.group(2))
        metrics["projected_max_basis"] = int(projected_header.group(3))
    projected_history = [
        {
            "iter": int(match.group(1)),
            "subspace_dim": int(match.group(2)),
            "active_block": int(match.group(3)),
            "nconv": int(match.group(4)),
            "newly_locked": int(match.group(5)),
        }
        for match in re.finditer(
            r"bjlanczos_projected_block iter=(\d+)\s+subspace=(\d+)\s+active_block=(\d+)\s+nconv=(\d+)\s+newly_locked=(\d+)",
            log_text,
        )
    ]
    if projected_history:
        cumulative_points = []
        cumulative_op_apply = 0
        previous_subspace = None
        for item in projected_history:
            subspace_dim = item["subspace_dim"]
            if previous_subspace is None:
                cumulative_op_apply += subspace_dim
            elif subspace_dim > previous_subspace:
                cumulative_op_apply += subspace_dim - previous_subspace
            cumulative_points.append(
                {
                    "op_apply_count": cumulative_op_apply,
                    "subspace_dim": subspace_dim,
                    "nconv": item["nconv"],
                }
            )
            previous_subspace = subspace_dim
        metrics["bjlanczos_projected_history"] = projected_history
        metrics["basis_dim_max"] = max(item["subspace_dim"] for item in projected_history)
        metrics["op_apply_count"] = cumulative_op_apply
        metrics["op_apply_count_source"] = "projected_block_cumulative_subspace_growth"
        metrics["nconv_vs_op_apply_count"] = cumulative_points
    projected_counts = re.search(
        r"bjlanczos_projected_counts\s+st_apply=(\d+)(?:\s+block_calls=(\d+)\s+block_rhs=(\d+))?\s+residual_checks=(\d+)",
        log_text,
    )
    if projected_counts:
        metrics["projected_st_apply_count"] = int(projected_counts.group(1))
        if projected_counts.group(2) is not None:
            metrics["block_st_apply_calls"] = int(projected_counts.group(2))
            metrics["block_st_apply_rhs_count"] = int(projected_counts.group(3))
        metrics["projected_residual_count"] = int(projected_counts.group(4))
        metrics["op_apply_count"] = metrics["projected_st_apply_count"]
        metrics["op_apply_count_source"] = "projected_block_logged_st_apply"
    operator_counts = re.search(
        r"bjlanczos_operator_counts\s+direct_st_apply=(\d+)(?:\s+block_st_apply_calls=(\d+)\s+block_st_apply_rhs=(\d+))?\s+bv_matmult=(\d+)\s+total_st_operator_apply=(\d+)\s+residual_checks=(\d+)",
        log_text,
    )
    if operator_counts:
        metrics["direct_st_apply_count"] = int(operator_counts.group(1))
        if operator_counts.group(2) is not None:
            metrics["block_st_apply_calls"] = int(operator_counts.group(2))
            metrics["block_st_apply_rhs_count"] = int(operator_counts.group(3))
        metrics["bv_matmult_count"] = int(operator_counts.group(4))
        metrics["total_st_operator_apply"] = int(operator_counts.group(5))
        metrics["operator_residual_count"] = int(operator_counts.group(6))
        metrics["op_apply_count"] = metrics["total_st_operator_apply"]
        metrics["op_apply_count_source"] = "bjlanczos_logged_total_st_operator_apply"
    operator_rhs = re.search(
        r"bjlanczos_operator_rhs\s+expansion_rhs=(\d+)\s+ritz_transform_rhs=(\d+)\s+restart_rhs=(\d+)",
        log_text,
    )
    if operator_rhs:
        metrics["expansion_rhs_count"] = int(operator_rhs.group(1))
        metrics["ritz_transform_rhs_count"] = int(operator_rhs.group(2))
        metrics["restart_rhs_count"] = int(operator_rhs.group(3))
    st_apply_counts = [
        int(match.group(1))
        for match in re.finditer(r"^\s*STApply\s+(\d+)\b", log_text, re.MULTILINE)
    ]
    if st_apply_counts:
        # PETSc may print more than one logging stage.  Each STApply row is a
        # cumulative event count, so use the largest reported count rather
        # than summing duplicated stage summaries.
        metrics["st_apply_count"] = max(st_apply_counts)
        metrics["st_apply_count_source"] = "petsc_log_view"
    jlanczos_generated_history = [
        {
            "iter": int(match.group(1)),
            "phase": match.group(2),
            "start_col": int(match.group(3)),
            "target_end": int(match.group(4)),
            "end_col": int(match.group(5)),
            "generated": int(match.group(6)),
            "nconv_before": int(match.group(7)),
            "l_old": int(match.group(8)),
            "breakdown": bool(int(match.group(9))),
        }
        for match in re.finditer(
            r"jlanczos_generated iter=(\d+)\s+phase=(\S+)\s+start_col=(\d+)\s+target_end=(\d+)\s+end_col=(\d+)\s+generated=(\d+)\s+nconv_before=(\d+)\s+l_old=(\d+)\s+breakdown=(\d+)",
            log_text,
        )
    ]
    if jlanczos_generated_history:
        metrics["jlanczos_generated_history"] = jlanczos_generated_history
        metrics["basis_dim_max"] = max(item["end_col"] for item in jlanczos_generated_history)
        metrics["op_apply_count"] = sum(item["generated"] for item in jlanczos_generated_history)
        metrics["op_apply_count_source"] = "jlanczos_generated_log"
    krylovschur_generated_history = [
        {
            "iter": int(match.group(1)),
            "phase": match.group(2),
            "start_col": int(match.group(3)),
            "target_end": int(match.group(4)),
            "end_col": int(match.group(5)),
            "generated": int(match.group(6)),
            "nconv_before": int(match.group(7)),
            "l_old": int(match.group(8)),
            "breakdown": bool(int(match.group(9))),
        }
        for match in re.finditer(
            r"krylovschur_generated iter=(\d+)\s+phase=(\S+)\s+start_col=(\d+)\s+target_end=(\d+)\s+end_col=(\d+)\s+generated=(\d+)\s+nconv_before=(\d+)\s+l_old=(\d+)\s+breakdown=(\d+)",
            log_text,
        )
    ]
    if krylovschur_generated_history:
        metrics["krylovschur_generated_history"] = krylovschur_generated_history
        metrics["basis_dim_max"] = max(item["end_col"] for item in krylovschur_generated_history)
        metrics["op_apply_count"] = sum(item["generated"] for item in krylovschur_generated_history)
        metrics["op_apply_count_source"] = "krylovschur_generated_log"
    nconv_history = [
        int(match.group(1)) for match in re.finditer(r"^nconv=(\d+)", log_text, re.MULTILINE)
    ]
    if nconv_history:
        metrics["nconv_history"] = nconv_history
    signature_history = [
        {
            "iter": int(match.group(1)),
            "tag": match.group(2),
            "nconv": int(match.group(3)),
            "l_new": int(match.group(4)),
            "active": int(match.group(5)),
            "max_diag_err_ds": float(match.group(6)),
            "max_diag_err_bv": float(match.group(7)),
            "max_offdiag": float(match.group(8)),
            "max_ds_bv": float(match.group(9)),
            "pos": int(match.group(10)),
            "neg": int(match.group(11)),
        }
        for match in re.finditer(
            r"^bjlanczos_signature\s+iter=(\d+)\s+tag=(\S+)\s+nconv=(\d+)\s+l_new=(\d+)\s+active=(\d+)\s+max_diag_err_ds=({0})\s+max_diag_err_bv=({0})\s+max_offdiag=({0})(?:\s+max_offdiag_i=-?\d+\s+max_offdiag_j=-?\d+)?\s+max_ds_bv=({0})\s+pos=(\d+)\s+neg=(\d+)".format(
                FLOAT_RE
            ),
            log_text,
            re.MULTILINE,
        )
    ]
    if signature_history:
        metrics["bjlanczos_signature_history"] = signature_history
        for field in (
            "max_diag_err_ds",
            "max_diag_err_bv",
            "max_offdiag",
            "max_ds_bv",
        ):
            metrics[f"bjlanczos_signature_{field}"] = max(
                item[field] for item in signature_history
            )
    keep_history = [
        {
            "iter": int(match.group(1)),
            "nconv": int(match.group(2)),
            "active": int(match.group(3)),
            "requested": int(match.group(4)),
            "target": int(match.group(5)),
            "capacity": int(match.group(6)),
            "available_nonspurious": int(match.group(7)),
            "skipped_spurious": int(match.group(8)),
            "selected": int(match.group(9)),
            "target_ncv": int(match.group(10)),
            "block_size": int(match.group(11)),
            "aligned": bool(int(match.group(12))),
        }
        for match in re.finditer(
            r"^bjlanczos_keep\s+iter=(\d+)\s+nconv=(\d+)\s+active=(\d+)\s+requested=(\d+)\s+target=(\d+)\s+capacity=(\d+)\s+available_nonspurious=(\d+)\s+skipped_spurious=(\d+)\s+selected=(\d+)\s+target_ncv=(\d+)\s+block_size=(\d+)\s+aligned=(\d+)",
            log_text,
            re.MULTILINE,
        )
    ]
    if keep_history:
        metrics["bjlanczos_keep_history"] = keep_history
    keep_basis_history = [
        {
            "iter": int(match.group(1)),
            "source": match.group(2),
            "nconv": int(match.group(3)),
            "kept": int(match.group(4)),
        }
        for match in re.finditer(
            r"^bjlanczos_keep_basis\s+iter=(\d+)\s+source=(\S+)\s+nconv=(\d+)\s+kept=(\d+)",
            log_text,
            re.MULTILINE,
        )
    ]
    metrics["bjlanczos_keep_basis_history"] = keep_basis_history
    metrics["bjlanczos_keep_basis_q_count"] = sum(
        item["source"] == "DS_MAT_Q" for item in keep_basis_history
    )
    tail_residual_history = [
        {
            "nconv": int(match.group(1)),
            "kept": int(match.group(2)),
            "requested": int(match.group(3)),
            "built": int(match.group(4)),
            "breakdown": bool(int(match.group(5))),
        }
        for match in re.finditer(
            r"^bjlanczos_residual_block\s+nconv=(\d+)\s+kept=(\d+)\s+requested=(\d+)\s+built=(\d+)\s+breakdown=(\d+)\s+source=lanczos_tail$",
            log_text,
            re.MULTILINE,
        )
        if int(match.group(4)) > 0 and int(match.group(5)) == 0
    ]
    metrics["bjlanczos_tail_residual_history"] = tail_residual_history
    metrics["bjlanczos_tail_residual_restart_count"] = len(tail_residual_history)
    metrics["jlanczos_restart_count"] = len(
        re.findall(r"^jlanczos_restart\s", log_text, re.MULTILINE)
    )
    metrics["bjlanczos_restart_count"] = len(
        re.findall(r"^(?:bjlanczos_projected_block restart|bjlanczos_restart)\s", log_text, re.MULTILINE)
    )
    random_fill_history = [
        {
            "reason": match.group(1),
            "iter": int(match.group(2)),
            "col": int(match.group(3)),
            "count": int(match.group(4)),
        }
        for match in re.finditer(
            r"^bjlanczos_random_fill\s+reason=(\w+)\s+iter=(\d+)\s+col=(\d+)\s+count=(\d+)",
            log_text,
            re.MULTILINE,
        )
    ]
    metrics["bjlanczos_random_fill_history"] = random_fill_history
    random_fill_summary = re.search(
        r"^bjlanczos_random_fill_summary\s+seed=(\d+)\s+iteration=(\d+)",
        log_text,
        re.MULTILINE,
    )
    if random_fill_summary:
        seed_random_fill_count = int(random_fill_summary.group(1))
        iteration_random_fill_count = int(random_fill_summary.group(2))
    else:
        seed_random_fill_count = sum(
            item["reason"] == "seed" for item in random_fill_history
        )
        iteration_random_fill_count = sum(
            item["reason"] != "seed" for item in random_fill_history
        )
    forbidden_random_fills = [
        item
        for item in random_fill_history
        if item["reason"] in ("recovery", "restart")
    ]
    metrics["bjlanczos_seed_random_fill_count"] = seed_random_fill_count
    metrics["bjlanczos_iteration_random_fill_count"] = iteration_random_fill_count
    metrics["bjlanczos_random_fill_count"] = iteration_random_fill_count
    metrics["bjlanczos_forbidden_random_fill_count"] = len(forbidden_random_fills)
    candidate_re = re.compile(
        r"^bjlanczos_restart_residual_candidate\s+order=(\d+)\s+index=(\d+)\s+bnd=({0})\s+size=(\d+)\s+selected=(\d+)\s+rank=(\d+)".format(FLOAT_RE)
    )
    residual_batches = []
    current_batch = []
    for line in log_text.splitlines():
        candidate_match = candidate_re.match(line)
        if candidate_match:
            current_batch.append(
                {
                    "order": int(candidate_match.group(1)),
                    "index": int(candidate_match.group(2)),
                    "bnd": float(candidate_match.group(3)),
                    "size": int(candidate_match.group(4)),
                    "selected": bool(int(candidate_match.group(5))),
                    "rank": int(candidate_match.group(6)),
                }
            )
        elif line.startswith("bjlanczos_restart_residual_bqr "):
            residual_batches.append(current_batch)
            current_batch = []
    if current_batch:
        residual_batches.append(current_batch)
    if residual_batches:
        order_valid = True
        pair_valid = True
        for batch in residual_batches:
            for previous, current in zip(batch, batch[1:]):
                scale = max(1.0, abs(previous["bnd"]), abs(current["bnd"]))
                if current["bnd"] < previous["bnd"] - 100.0 * sys.float_info.epsilon * scale:
                    order_valid = False
            indices = {item["index"] for item in batch}
            for item in batch:
                if item["size"] == 2 and item["index"] + 1 in indices:
                    pair_valid = False
        metrics["bjlanczos_residual_batches"] = residual_batches
        metrics["bjlanczos_residual_pair_valid"] = pair_valid
        metrics["bjlanczos_residual_order_valid"] = order_valid and pair_valid
    restart_cols = [
        int(match.group(1)) for match in re.finditer(r"\b(?:col|end_col)=(\d+)", log_text)
    ]
    if restart_cols and "basis_dim_max" not in metrics:
        metrics["basis_dim_max"] = max(restart_cols)
    return metrics


def derive_work_metrics(result, method_params):
    config = extract_method_config_metrics(method_params.get("args", []))
    result["solver_config"] = config
    for key, value in config.items():
        result.setdefault(key, value)

    iterations = safe_int(result.get("iterations"))
    ncv = config.get("ncv")
    mpd = config.get("mpd")
    nconv = safe_int(result.get("nconv"))
    basis_dim = safe_int(result.get("basis_dim_max"))
    method = method_params.get("method_variant")

    if result.get("op_apply_count") is None:
        if basis_dim is not None:
            result["op_apply_count"] = basis_dim
            result["op_apply_count_source"] = "basis_dim_max"
        elif method in KRYLOV_VECTOR_METHODS and iterations is not None and (mpd or ncv):
            vectors_per_restart = mpd or ncv
            result["op_apply_count"] = iterations * vectors_per_restart
            result["op_apply_count_source"] = "estimated_outer_iterations_times_mpd"
            result["op_apply_vectors_per_restart"] = vectors_per_restart
        elif iterations is not None:
            result["op_apply_count"] = iterations
            result["op_apply_count_source"] = "eps_iterations"

    if result.get("basis_dim_max") is None and ncv:
        result["basis_dim_max"] = ncv
        result["basis_dim_source"] = "configured_ncv"
    else:
        result.setdefault("basis_dim_source", result.get("op_apply_count_source"))

    if not result.get("nconv_vs_op_apply_count"):
        op_apply_count = safe_int(result.get("op_apply_count"))
        if op_apply_count is not None and nconv is not None:
            result["nconv_vs_op_apply_count"] = [{"op_apply_count": op_apply_count, "nconv": nconv}]


def build_efficiency_report(method_results, comparisons):
    nconv_series = []
    residual_series = []
    eig_error_series = []
    implementation = []

    for result in method_results:
        method = result["method"]
        op_apply_count = safe_int(result.get("op_apply_count"))
        nconv = safe_int(result.get("nconv"))
        comparison = comparisons.get(method, {})
        eig_error = comparison.get("max_abs_error")

        nconv_series.append(
            {
                "method": method,
                "eps_type": result.get("eps_type", method),
                "points": result.get("nconv_vs_op_apply_count")
                or [{"op_apply_count": op_apply_count, "nconv": nconv}],
                "op_apply_count_source": result.get("op_apply_count_source"),
            }
        )
        residual_series.append(
            {
                "method": method,
                "eps_type": result.get("eps_type", method),
                "op_apply_count": op_apply_count,
                "max_true_residual": result.get("max_true_residual"),
                "max_true_abs_residual": result.get("max_true_abs_residual"),
                "source": result.get("max_true_residual_source"),
            }
        )
        eig_error_series.append(
            {
                "method": method,
                "eps_type": result.get("eps_type", method),
                "op_apply_count": op_apply_count,
                "max_abs_error": eig_error,
                "max_rel_error": comparison.get("max_rel_error"),
                "compared": comparison.get("compared"),
                "source": "baseline_comparison" if comparison else None,
            }
        )
        implementation.append(
            {
                "method": method,
                "eps_type": result.get("eps_type", method),
                "wall_time_sec": result.get("run_wall_time_sec", result.get("duration_sec")),
                "epssolve_seconds": result.get("epssolve_seconds"),
                "op_apply_count": op_apply_count,
                "st_apply_count": result.get("st_apply_count"),
                "st_apply_count_source": result.get("st_apply_count_source"),
                "time_per_op_apply_sec": safe_ratio(result.get("epssolve_seconds"), op_apply_count),
                "nconv": nconv,
                "time_per_converged_eigenpair_sec": safe_ratio(result.get("epssolve_seconds"), nconv),
                "memory_rss_peak_mib": result.get("memory_rss_peak_mib"),
                "memory_petsc_malloc_peak_mib": result.get("memory_petsc_malloc_peak_mib"),
            }
        )

    return {
        "algorithmic_efficiency": {
            "nconv_vs_op_apply_count": nconv_series,
            "max_true_residual_vs_op_apply_count": residual_series,
            "eig_error_vs_op_apply_count": eig_error_series,
        },
        "implementation_efficiency": implementation,
    }


def build_efficiency_summary(method_results, comparisons, baseline_method=BASELINE_METHOD):
    entries = []
    max_nconv = max(
        (value for value in (safe_int(result.get("nconv")) for result in method_results) if value is not None),
        default=None,
    )

    for result in method_results:
        method = result["method"]
        op_apply_count = safe_int(result.get("op_apply_count"))
        nconv = safe_int(result.get("nconv"))
        comparison = comparisons.get(method, {})
        nconv_per_op = safe_ratio(nconv, op_apply_count)
        time_per_op = safe_ratio(result.get("epssolve_seconds"), op_apply_count)
        notes = []

        if method == baseline_method:
            eig_error = 0.0
            eig_error_source = "baseline_self"
        else:
            eig_error = comparison.get("max_abs_error")
            eig_error_source = "baseline_comparison" if comparison else None

        if max_nconv is not None and nconv is not None and nconv < max_nconv:
            notes.append(f"nconv below best observed value {max_nconv}")
        if result.get("max_true_residual") is None:
            notes.append("true residual unavailable")
        if method != baseline_method and not comparison:
            notes.append("eigenvalue comparison unavailable")
        if str(result.get("op_apply_count_source", "")).startswith("estimated_"):
            notes.append(
                f"op_apply_count is estimated from EPS iterations * {result.get('op_apply_vectors_per_restart', 'vectors_per_restart')}"
            )

        entries.append(
            {
                "method": method,
                "eps_type": result.get("eps_type", method),
                "status": result.get("status"),
                "nconv": nconv,
                "op_apply_count": op_apply_count,
                "st_apply_count": result.get("st_apply_count"),
                "nconv_per_op_apply": nconv_per_op,
                "max_true_residual": result.get("max_true_residual"),
                "max_abs_eig_error_vs_baseline": eig_error,
                "epssolve_seconds": result.get("epssolve_seconds"),
                "time_per_op_apply_sec": time_per_op,
                "notes": notes,
                "sources": {
                    "op_apply_count": result.get("op_apply_count_source"),
                    "st_apply_count": result.get("st_apply_count_source"),
                    "eig_error": eig_error_source,
                    "true_residual": result.get("max_true_residual_source"),
                },
            }
        )

    by_nconv_per_op = [
        entry["method"]
        for entry in sorted(
            entries,
            key=lambda item: (
                item["nconv_per_op_apply"] is not None,
                item["nconv_per_op_apply"] or -math.inf,
            ),
            reverse=True,
        )
        if entry["nconv_per_op_apply"] is not None
    ]
    by_time_per_op = [
        entry["method"]
        for entry in sorted(
            entries,
            key=lambda item: (
                item["time_per_op_apply_sec"] is None,
                item["time_per_op_apply_sec"] if item["time_per_op_apply_sec"] is not None else math.inf,
            ),
        )
        if entry["time_per_op_apply_sec"] is not None
    ]

    return {
        "primary_metric": "nconv_per_op_apply",
        "ranking": {
            "by_nconv_per_op_apply": by_nconv_per_op,
            "by_time_per_op_apply": by_time_per_op,
        },
        "methods": entries,
        "how_to_read": {
            "nconv_per_op_apply": "higher is better when convergence quality is comparable",
            "max_true_residual": "lower is better",
            "max_abs_eig_error_vs_baseline": "lower is better; baseline self-error is 0",
            "time_per_op_apply_sec": "lower is better for implementation cost",
        },
    }


def build_efficiency_ratio_report(method_results, comparisons, baseline_method=BASELINE_METHOD):
    baseline_result = next(
        (result for result in method_results if result.get("method") == baseline_method),
        None,
    )
    baseline_eps_type = (
        baseline_result.get("eps_type", baseline_method)
        if baseline_result
        else BASELINE_METHOD
    )
    metrics = []
    for result in method_results:
        method = result["method"]
        op_apply_count = safe_int(result.get("op_apply_count"))
        nconv = safe_int(result.get("nconv"))
        comparison = comparisons.get(method, {})
        notes = []

        if method == baseline_method:
            eig_error = 0.0
            eig_error_source = "baseline_self"
            compared = None
        else:
            eig_error = comparison.get("max_abs_error")
            eig_error_source = "baseline_comparison" if comparison else None
            compared = comparison.get("compared")

        if op_apply_count is None:
            notes.append("missing_op_apply_count")
        elif op_apply_count == 0:
            notes.append("zero_op_apply_count")
        if result.get("max_true_residual") is None:
            notes.append("missing_true_residual")
        if method != baseline_method and not comparison:
            notes.append("missing_eig_comparison")

        metrics.append(
            {
                "method": method,
                "run_name": method,
                "eps_type": result.get("eps_type", method),
                "status": result.get("status"),
                "op_apply_count": op_apply_count,
                "op_apply_count_source": result.get("op_apply_count_source"),
                "st_apply_count": result.get("st_apply_count"),
                "st_apply_count_source": result.get("st_apply_count_source"),
                "nconv": nconv,
                "nconv_per_op_apply": safe_ratio(nconv, op_apply_count),
                "max_true_residual": result.get("max_true_residual"),
                "max_true_residual_per_op_apply": safe_ratio(
                    result.get("max_true_residual"), op_apply_count
                ),
                "max_abs_eig_error": eig_error,
                "eig_error_per_op_apply": safe_ratio(eig_error, op_apply_count),
                "eig_error_source": eig_error_source,
                "compared_eigenvalues": compared,
                "notes": notes,
            }
        )

    return {
        "generated_by": "-efficiency",
        "baseline_method": baseline_method,
        "baseline_run_name": baseline_method,
        "baseline_eps_type": baseline_eps_type,
        "metrics": metrics,
        "interpretation": {
            "nconv_per_op_apply": "higher_is_better",
            "max_true_residual_per_op_apply": "lower_is_better",
            "eig_error_per_op_apply": "lower_is_better",
        },
    }


def load_eigs_csv(csv_path):
    values = []
    if not Path(csv_path).exists():
        return values
    with Path(csv_path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            try:
                real = float(row["inv_lambda_real"])
                imag = float(row["inv_lambda_imag"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isnan(real) or math.isnan(imag):
                continue
            values.append(
                {
                    "index": int(row.get("index", len(values))),
                    "real": real,
                    "imag": imag,
                }
            )
    return values


def relative_error(actual, expected):
    scale = max(1.0, abs(expected))
    return abs(actual - expected) / scale


def minimum_cost_assignment(costs):
    """Return the minimum-cost one-to-one column assignment for each row."""
    row_count = len(costs)
    col_count = len(costs[0]) if row_count else 0
    if row_count == 0:
        return []
    if row_count > col_count:
        raise ValueError("minimum_cost_assignment requires rows <= columns")

    # Hungarian algorithm for a rectangular row_count x col_count matrix.
    u = [0.0] * (row_count + 1)
    v = [0.0] * (col_count + 1)
    p = [0] * (col_count + 1)
    way = [0] * (col_count + 1)
    for row in range(1, row_count + 1):
        p[0] = row
        minv = [math.inf] * (col_count + 1)
        used = [False] * (col_count + 1)
        col0 = 0
        while True:
            used[col0] = True
            row0 = p[col0]
            delta = math.inf
            col1 = 0
            for col in range(1, col_count + 1):
                if used[col]:
                    continue
                current = costs[row0 - 1][col - 1] - u[row0] - v[col]
                if current < minv[col]:
                    minv[col] = current
                    way[col] = col0
                if minv[col] < delta:
                    delta = minv[col]
                    col1 = col
            for col in range(col_count + 1):
                if used[col]:
                    u[p[col]] += delta
                    v[col] -= delta
                else:
                    minv[col] -= delta
            col0 = col1
            if p[col0] == 0:
                break
        while True:
            col1 = way[col0]
            p[col0] = p[col1]
            col0 = col1
            if col0 == 0:
                break

    assignment = [None] * row_count
    for col in range(1, col_count + 1):
        if p[col] != 0:
            assignment[p[col] - 1] = col - 1
    return assignment


def compare_method_eigs(baseline_values, method_values, compare_count, abs_tol, rel_tol):
    count = min(compare_count, len(baseline_values), len(method_values))
    items = []
    max_abs_error = 0.0
    max_rel_error = 0.0
    assignment = []
    if count:
        expected_values = baseline_values[:count]
        costs = []
        for expected in expected_values:
            expected_complex = complex(expected["real"], expected["imag"])
            costs.append(
                [
                    abs(complex(actual["real"], actual["imag"]) - expected_complex)
                    for actual in method_values
                ]
            )
        assignment = minimum_cost_assignment(costs)

    for index, method_index in enumerate(assignment):
        actual = method_values[method_index]
        expected = baseline_values[index]
        real_abs = abs(actual["real"] - expected["real"])
        imag_abs = abs(actual["imag"] - expected["imag"])
        real_rel = relative_error(actual["real"], expected["real"])
        imag_rel = relative_error(actual["imag"], expected["imag"])
        expected_complex = complex(expected["real"], expected["imag"])
        actual_complex = complex(actual["real"], actual["imag"])
        complex_abs = abs(actual_complex - expected_complex)
        complex_rel = complex_abs / max(1.0, abs(expected_complex))
        within_tolerance = complex_abs <= abs_tol or complex_rel <= rel_tol
        max_abs_error = max(max_abs_error, complex_abs)
        max_rel_error = max(max_rel_error, complex_rel)
        items.append(
            {
                "index": index,
                "method_index": method_index,
                "actual": actual,
                "baseline": expected,
                "real_abs_error": real_abs,
                "imag_abs_error": imag_abs,
                "real_rel_error": real_rel,
                "imag_rel_error": imag_rel,
                "complex_abs_error": complex_abs,
                "complex_rel_error": complex_rel,
                "within_tolerance": within_tolerance,
            }
        )
    enough_values = (
        compare_count >= 0
        and len(baseline_values) >= compare_count
        and len(method_values) >= compare_count
    )
    return {
        "compared": count,
        "requested": compare_count,
        "enough_values": enough_values,
        "abs_tol": abs_tol,
        "rel_tol": rel_tol,
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
        "all_within_tolerance": enough_values and all(item["within_tolerance"] for item in items),
        "items": items,
    }


def method_compare_count(params):
    compare_cfg = params.get("compare", {})
    if "compare_first_pairs" in compare_cfg and int(compare_cfg["compare_first_pairs"]) > 0:
        return int(compare_cfg["compare_first_pairs"]) * 2
    if "compare_first" in compare_cfg and int(compare_cfg["compare_first"]) > 0:
        return int(compare_cfg["compare_first"])
    return 4


def enforce_host_runtime(args):
    if args.allow_restricted_runtime or args.compare_only:
        return
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except OSError as exc:
        raise RuntimeError(
            "restricted runtime detected: cannot create AF_INET socket; "
            "run via test/run_regression_host.sh on host"
        ) from exc
    try:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
    except OSError as exc:
        raise RuntimeError(
            "restricted runtime detected: cannot bind/listen local socket; "
            "run via test/run_regression_host.sh on host"
        ) from exc
    finally:
        sock.close()


def resolve_build_root(raw_value):
    path = Path(raw_value)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def load_case_parameters(case_dir):
    raw = json.loads((case_dir / "parameters.json").read_text(encoding="utf-8"))
    mapping = {
        "case_dir": str(case_dir),
        "input_dir": str(case_dir / "input"),
        "ref_dir": str(case_dir / "ref"),
        "output_dir": str(case_dir / "output"),
    }
    params = resolve_placeholders(raw, mapping)

    matrix_dir = params.get("matrix_dir")
    if matrix_dir:
        matrix_path = Path(matrix_dir)
        if not matrix_path.is_absolute():
            matrix_path = (case_dir / matrix_path).resolve()
        mapping["matrix_dir"] = str(matrix_path)
        params["matrix_dir"] = str(matrix_path)
        params = resolve_placeholders(params, mapping)

    return params


def load_eps_type_configs(params):
    raw_configs = params.get("eps_types")
    if not raw_configs:
        return []
    if not isinstance(raw_configs, dict):
        raise ValueError("parameters.json field 'eps_types' must be an object keyed by run name")

    configs = []
    for run_name, raw_config in raw_configs.items():
        if (
            not isinstance(run_name, str)
            or not run_name
            or run_name.strip() != run_name
            or run_name in (".", "..")
            or "/" in run_name
            or "\\" in run_name
        ):
            raise ValueError(
                f"parameters.json field 'eps_types' contains invalid run name {run_name!r}"
            )
        if isinstance(raw_config, list):
            config = {"args": copy.deepcopy(raw_config)}
        elif raw_config is None:
            config = {"args": []}
        elif isinstance(raw_config, dict):
            config = copy.deepcopy(raw_config)
            config.setdefault("args", [])
        else:
            raise ValueError(
                f"parameters.json field 'eps_types.{run_name}' must be a list or object"
            )
        eps_type = config.pop("eps_type", run_name)
        if not isinstance(eps_type, str) or not eps_type or eps_type.strip() != eps_type:
            raise ValueError(
                f"parameters.json field 'eps_types.{run_name}.eps_type' "
                "must be a non-empty string"
            )
        configs.append((run_name, eps_type, config))

    configured_baseline = params.get("compare", {}).get("baseline_run")
    if configured_baseline:
        configs.sort(key=lambda item: 0 if item[0] == configured_baseline else 1)
    else:
        configs.sort(key=lambda item: 0 if item[1] == BASELINE_METHOD else 1)
    return configs


def ensure_clean_output(output_dir, preserve_run_log=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    removable = ["parsed.json", "compare.json", "status.txt"]
    if preserve_run_log:
        removable.append("build.log")
    else:
        removable.extend(["run.log", "build.log", "run_metadata.json"])
    for name in removable:
        target = output_dir / name
        if target.exists():
            target.unlink()


def resolve_build_dir(case_name, case_dir, params, args):
    build_cfg = params.get("build", {})
    explicit_dir = build_cfg.get("dir") or params.get("build_dir")
    if explicit_dir:
        build_dir = Path(explicit_dir)
        if not build_dir.is_absolute():
            build_dir = (case_dir / build_dir).resolve()
        return build_dir

    build_root = resolve_build_root(build_cfg.get("root", args.build_root))
    mode = build_cfg.get("mode", "target")
    if mode == "case":
        return build_root / "by_case" / case_name
    return build_root / "by_target" / params["build_target"]


def executable_path(build_dir, executable):
    return Path(build_dir) / "bin" / executable


def normalize_command_args(args):
    normalized = []
    for item in args:
        if isinstance(item, str):
            normalized.append(item.strip())
        else:
            normalized.append(str(item))
    return normalized


_FILE_HASH_CACHE = {}


def sha256_file(path):
    path = Path(path)
    stat = path.stat()
    cache_key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    cached = _FILE_HASH_CACHE.get(cache_key)
    if cached:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _FILE_HASH_CACHE[cache_key] = value
    return value


def canonical_solver_args(args):
    normalized = normalize_command_args(args)
    canonical = []
    index = 0
    while index < len(normalized):
        option = normalized[index]
        if option == "-eigs_out":
            index += 2 if index + 1 < len(normalized) else 1
            continue
        canonical.append(option)
        index += 1
    if "-log_view" not in canonical:
        canonical.append("-log_view")
    return canonical


def command_output(command, cwd):
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def file_identity(path, include_hash=False):
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "missing": True}
    stat = path.stat()
    identity = {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if include_hash and path.is_file():
        identity["sha256"] = sha256_file(path)
    return identity


def find_slepc_library(env):
    library_dir = Path(env["SLEPC_DIR"]) / env["PETSC_ARCH"] / "lib"
    candidates = sorted(library_dir.glob("libslepc.so*"))
    return candidates[0] if candidates else library_dir / "libslepc.so"


def build_run_metadata(params, build_dir, env):
    binary = executable_path(build_dir, params["executable"])
    matrix_dir = Path(params.get("matrix_dir", ""))
    matrices = {}
    if matrix_dir:
        for name in ("K", "C", "M", "M2"):
            candidate = matrix_dir / name
            if candidate.exists():
                matrices[name] = file_identity(candidate, include_hash=False)

    repo_root = PROJECT_ROOT.parent
    git_head = command_output(["git", "rev-parse", "HEAD"], repo_root)
    git_status = command_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], repo_root
    )
    payload = {
        "schema_version": 1,
        "solver_args": canonical_solver_args(params.get("args", [])),
        "mpi_processes": int(params.get("mpi_processes", 1)),
        "mpi_args": normalize_command_args(params.get("mpi_args", [])),
        "environment": {
            key: str(env.get(key, ""))
            for key in ("PETSC_DIR", "PETSC_ARCH", "SLEPC_DIR")
        },
        "binary": file_identity(binary, include_hash=True),
        "slepc_library": file_identity(find_slepc_library(env), include_hash=True),
        "matrices": matrices,
        "source": {
            "git_head": git_head,
            "dirty": bool(git_status),
            "dirty_paths_sha256": hashlib.sha256(git_status.encode("utf-8")).hexdigest(),
        },
    }
    if params.get("execution"):
        payload["execution"] = copy.deepcopy(params["execution"])
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return {
        "schema_version": 1,
        "fingerprint": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "generated_at": now_timestamp(),
        "payload": payload,
    }


def write_run_metadata(output_dir, metadata):
    (Path(output_dir) / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def build_target(build_target, build_dir, output_dir, env):
    build_log = output_dir / "build.log"
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    command = ["make", build_target, f"BUILD_DIR={build_dir}"]
    with build_log.open("w", encoding="utf-8") as stream:
        stream.write(f"START_TS: {now_timestamp()}\n")
        stream.write("CMD: " + " ".join(command) + "\n")
        stream.write(f"CWD: {PROJECT_ROOT}\n")
        stream.write(f"BUILD_DIR: {build_dir}\n\n")
        stream.flush()
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        stream.write(f"\nEND_TS: {now_timestamp()}\n")
        stream.write(f"EXIT_CODE: {completed.returncode}\n")
    return completed.returncode == 0


def run_case_command(executable, args, build_dir, output_dir, env, mpi_processes=1, mpi_args=None):
    run_log = output_dir / "run.log"
    binary = executable_path(build_dir, executable)
    command_args = normalize_command_args(args)
    if "-log_view" not in command_args:
        command_args.append("-log_view")
    command = [str(binary)] + command_args
    if mpi_processes and int(mpi_processes) > 1:
        command = ["mpiexec", "-n", str(int(mpi_processes))] + list(mpi_args or []) + command
    with run_log.open("w", encoding="utf-8") as stream:
        stream.write(f"START_TS: {now_timestamp()}\n")
        stream.write("CMD: " + " ".join(command) + "\n")
        stream.write(f"CWD: {PROJECT_ROOT}\n")
        stream.write(f"BUILD_DIR: {build_dir}\n\n")
        stream.flush()
        if not binary.exists():
            stream.write(f"missing executable: {binary}\n")
            stream.write(f"\nEND_TS: {now_timestamp()}\n")
            stream.write("EXIT_CODE: 127\n")
            return False
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        stream.write(f"\nEND_TS: {now_timestamp()}\n")
        stream.write(f"EXIT_CODE: {completed.returncode}\n")
    return completed.returncode == 0


def run_shared_st_batch_command(
    executable,
    command_args,
    build_dir,
    root_output_dir,
    env,
    mpi_processes=1,
    mpi_args=None,
):
    batch_log = Path(root_output_dir) / "shared_st_batch.log"
    binary = executable_path(build_dir, executable)
    command_args = normalize_command_args(command_args)
    if "-log_view" not in command_args:
        command_args.append("-log_view")
    command = [str(binary)] + command_args
    if mpi_processes and int(mpi_processes) > 1:
        command = ["mpiexec", "-n", str(int(mpi_processes))] + list(mpi_args or []) + command
    with batch_log.open("w", encoding="utf-8") as stream:
        stream.write(f"START_TS: {now_timestamp()}\n")
        stream.write("CMD: " + " ".join(command) + "\n")
        stream.write(f"CWD: {PROJECT_ROOT}\n")
        stream.write(f"BUILD_DIR: {build_dir}\n\n")
        stream.flush()
        if not binary.exists():
            stream.write(f"missing executable: {binary}\n")
            stream.write(f"\nEND_TS: {now_timestamp()}\n")
            stream.write("EXIT_CODE: 127\n")
            return 127, command, batch_log
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        stream.write(f"\nEND_TS: {now_timestamp()}\n")
        stream.write(f"EXIT_CODE: {completed.returncode}\n")
    return completed.returncode, command, batch_log


def split_shared_st_batch_log(batch_log, prepared_methods, command):
    text = Path(batch_log).read_text(encoding="utf-8", errors="replace")
    completed_indices = set()
    for index, (_run_name, _eps_type, method_params) in enumerate(prepared_methods):
        begin = re.search(
            rf"^SHARED_ST_RUN_BEGIN index={index}\b.*$", text, re.MULTILINE
        )
        end = re.search(
            rf"^SHARED_ST_RUN_END index={index}\b.*$", text, re.MULTILINE
        )
        if not begin or not end or end.start() < begin.start():
            continue
        line_end = text.find("\n", end.end())
        if line_end < 0:
            line_end = len(text)
        segment = text[begin.start() : line_end].rstrip() + "\n"
        event_stage = re.search(
            rf"^--- Event Stage \d+: solve_run_{index}\s*$", text, re.MULTILINE
        )
        if event_stage:
            following = text[event_stage.end() :]
            boundaries = [
                match.start()
                for pattern in (r"^--- Event Stage \d+:", r"^Object Type\s")
                for match in [re.search(pattern, following, re.MULTILINE)]
                if match
            ]
            stage_end = event_stage.end() + (min(boundaries) if boundaries else len(following))
            segment += "\n" + text[event_stage.start() : stage_end].rstrip() + "\n"
        method_output_dir = Path(method_params["output_dir"])
        method_output_dir.mkdir(parents=True, exist_ok=True)
        (method_output_dir / "run.log").write_text(
            "CMD: " + " ".join(command) + "\n"
            f"BATCH_LOG: {batch_log}\n\n"
            + segment,
            encoding="utf-8",
        )
        completed_indices.add(index)
    return completed_indices


def write_shared_factorization_metrics(batch_log, root_output_dir, run_count):
    text = Path(batch_log).read_text(encoding="utf-8", errors="replace")
    setup_match = re.search(
        rf"^SHARED_ST_SETUP_END duration=({FLOAT_RE})$", text, re.MULTILINE
    )
    factor_counts = [
        int(match.group(1))
        for match in re.finditer(r"^\s*MatLUFactorNum\s+(\d+)\b", text, re.MULTILINE)
    ]
    data = {
        "execution_mode": "single_process_shared_st",
        "run_count": run_count,
        "shared_st_setup_seconds": float(setup_match.group(1)) if setup_match else None,
        "mat_lu_factor_numeric_count": sum(factor_counts) if factor_counts else None,
        "factorization_verified_once": sum(factor_counts) == 1,
        "batch_log": str(batch_log),
    }
    (Path(root_output_dir) / "shared_factorization.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    return data


def ensure_legacy_executable(params, built_targets, output_dir, env):
    executable = params.get("executable")
    if not executable:
        return True

    binary = Path(executable)
    if not binary.is_absolute():
        binary = (PROJECT_ROOT / binary).resolve()
    if binary.exists():
        return True

    target = binary.name
    if binary.parent.name == "bin" and binary.parent.parent.name:
        build_dir = binary.parent.parent
    else:
        build_dir = BUILD_ROOT / "legacy_default"

    build_key = (target, str(build_dir))
    if build_key in built_targets:
        return executable_path(build_dir, target).exists()

    ok = build_target(target, build_dir, output_dir, env)
    if ok:
        built_targets.add(build_key)
    return ok


def run_legacy_case(case_name, case_dir, params, built_targets, args):
    output_dir = Path(params.get("output_dir", str(case_dir / "output")))
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_clean_output(output_dir, preserve_run_log=False)
    env = default_env()
    env.update(params.get("env", {}))

    start = time.time()
    case_result = {"case_name": case_name, "status": "PASS", "duration_sec": 0.0}

    if args.compare_only:
        summary = output_dir / "summary.csv"
        if summary.exists():
            write_status(output_dir, "PASS")
        else:
            write_status(output_dir, "FAIL_COMPARE")
            case_result["status"] = "FAIL_COMPARE"
        case_result["duration_sec"] = time.time() - start
        return case_result

    if not ensure_legacy_executable(params, built_targets, output_dir, env):
        write_status(output_dir, "FAIL_BUILD")
        case_result["status"] = "FAIL_BUILD"
        case_result["duration_sec"] = time.time() - start
        return case_result

    if args.build_only:
        write_status(output_dir, "BUILD_ONLY")
        case_result["status"] = "BUILD_ONLY"
        case_result["duration_sec"] = time.time() - start
        return case_result

    scripts = [
        case_dir / "input" / "run_benchmark.sh",
        case_dir / "input" / "run_nev_benchmark.sh",
        case_dir / "input" / "run_blocksize_benchmark.sh",
    ]
    scripts = [script for script in scripts if script.exists()]
    if not scripts:
        write_status(output_dir, "FAIL_MISSING_RUN_SCRIPT")
        case_result["status"] = "FAIL_MISSING_RUN_SCRIPT"
        case_result["duration_sec"] = time.time() - start
        return case_result

    for script in scripts:
        script_log = output_dir / f"{script.stem}.runner.log"
        with script_log.open("w", encoding="utf-8") as stream:
            stream.write(f"START_TS: {now_timestamp()}\n")
            stream.write(f"CMD: {script}\n")
            stream.write(f"CWD: {PROJECT_ROOT}\n\n")
            stream.flush()
            completed = subprocess.run(
                [str(script)],
                cwd=PROJECT_ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            stream.write(f"\nEND_TS: {now_timestamp()}\n")
            stream.write(f"EXIT_CODE: {completed.returncode}\n")
        if completed.returncode != 0:
            write_status(output_dir, "FAIL_RUN")
            case_result["status"] = "FAIL_RUN"
            case_result["duration_sec"] = time.time() - start
            return case_result

    write_status(output_dir, "PASS")
    case_result["duration_sec"] = time.time() - start
    return case_result


def write_status(output_dir, status):
    (output_dir / "status.txt").write_text(status + "\n", encoding="utf-8")


def build_standard_case(case_name, params, build_dir, output_dir, env, built_targets):
    target = params["build_target"]
    build_key = (target, str(build_dir))
    if build_key not in built_targets:
        if not build_target(target, build_dir, output_dir, env):
            return False
        built_targets.add(build_key)
    else:
        (output_dir / "build.log").write_text(
            f"reused build target {target} earlier in this regression run\n"
            f"BUILD_DIR={build_dir}\n"
            f"BINARY={executable_path(build_dir, params['executable'])}\n",
            encoding="utf-8",
        )
    return True


def parse_standard_output(params, output_dir):
    parsed = parse_log(params["parser"]["kind"], output_dir / "run.log")
    parsed.update(extract_run_metrics(output_dir / "run.log"))
    (output_dir / "parsed.json").write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    return parsed


def nconv_failed(parsed):
    try:
        nconv_value = int(parsed.get("nconv")) if parsed.get("nconv") is not None else None
    except (TypeError, ValueError):
        nconv_value = None
    return nconv_value is not None and nconv_value <= 0


def new_method_result(run_name, eps_type, method_output_dir):
    return {
        "method": run_name,
        "run_name": run_name,
        "eps_type": eps_type,
        "status": "PASS",
        "duration_sec": 0.0,
        "output_dir": str(method_output_dir),
        "eigs_csv": str(Path(method_output_dir) / "eigs.csv"),
    }


def parse_and_validate_method_output(method_params, method_output_dir, result, start):
    try:
        parsed = parse_standard_output(method_params, method_output_dir)
    except Exception as exc:
        (Path(method_output_dir) / "parsed.json").write_text(
            json.dumps({"status": "error", "message": str(exc)}, indent=2),
            encoding="utf-8",
        )
        write_status(method_output_dir, "FAIL_PARSE")
        result["status"] = "FAIL_PARSE"
        result["duration_sec"] = time.time() - start
        return result

    result["iterations"] = parsed.get("iterations")
    result["nconv"] = parsed.get("nconv")
    result["b_orth_err"] = parsed.get("b_orth_err")
    result["epssolve_seconds"] = parsed.get("epssolve_seconds")
    result["epssetup_seconds"] = parsed.get("epssetup_seconds")
    result["eps_iteration_seconds"] = parsed.get("eps_iteration_seconds")
    result["run_wall_time_sec"] = parsed.get("run_wall_time_sec")
    result["problem_type"] = parsed.get("problem_type")
    result["requested_eps_type"] = parsed.get("requested_eps_type")
    result["active_eps_type"] = parsed.get("active_eps_type")
    result["max_true_residual"] = parsed.get("max_true_residual")
    result["compare_count"] = method_compare_count(method_params)
    result["check_nconv_min"] = method_params.get("compare", {}).get("check_nconv_min")
    result["max_true_abs_residual"] = parsed.get("max_true_abs_residual")
    result["max_backward_residual"] = parsed.get("max_backward_residual")
    result["max_true_residual_source"] = parsed.get("max_true_residual_source")
    result["jlanczos_restart_count"] = parsed.get("jlanczos_restart_count")
    result["bjlanczos_restart_count"] = parsed.get("bjlanczos_restart_count")
    result["bjlanczos_keep_basis_q_count"] = parsed.get(
        "bjlanczos_keep_basis_q_count"
    )
    result["bjlanczos_tail_residual_restart_count"] = parsed.get(
        "bjlanczos_tail_residual_restart_count"
    )
    result["bjlanczos_residual_order_valid"] = parsed.get("bjlanczos_residual_order_valid")
    result["memory_rss_peak_mib"] = parsed.get("memory_rss_peak_mib")
    result["memory_petsc_malloc_peak_mib"] = parsed.get("memory_petsc_malloc_peak_mib")
    result["basis_dim_max"] = parsed.get("basis_dim_max")
    result["op_apply_count"] = parsed.get("op_apply_count")
    result["op_apply_count_source"] = parsed.get("op_apply_count_source")
    result["st_apply_count"] = parsed.get("st_apply_count")
    result["st_apply_count_source"] = parsed.get("st_apply_count_source")
    result["nconv_vs_op_apply_count"] = parsed.get("nconv_vs_op_apply_count")
    result["direct_st_apply_count"] = parsed.get("direct_st_apply_count")
    result["block_st_apply_calls"] = parsed.get("block_st_apply_calls")
    result["block_st_apply_rhs_count"] = parsed.get("block_st_apply_rhs_count")
    result["bv_matmult_count"] = parsed.get("bv_matmult_count")
    result["total_st_operator_apply"] = parsed.get("total_st_operator_apply")
    result["operator_residual_count"] = parsed.get("operator_residual_count")
    result["expansion_rhs_count"] = parsed.get("expansion_rhs_count")
    result["ritz_transform_rhs_count"] = parsed.get("ritz_transform_rhs_count")
    result["restart_rhs_count"] = parsed.get("restart_rhs_count")
    for field in (
        "bjlanczos_signature_max_diag_err_ds",
        "bjlanczos_signature_max_diag_err_bv",
        "bjlanczos_signature_max_offdiag",
        "bjlanczos_signature_max_ds_bv",
    ):
        result[field] = parsed.get(field)
    if parsed.get("projected_block") is not None:
        result["projected_block"] = parsed.get("projected_block")
        result["projected_max_basis"] = parsed.get("projected_max_basis")
        result["projected_seed_dim"] = parsed.get("projected_seed_dim")
        result["projected_st_apply_count"] = parsed.get("projected_st_apply_count")
        result["projected_residual_count"] = parsed.get("projected_residual_count")
    derive_work_metrics(result, method_params)

    if nconv_failed(parsed):
        write_status(method_output_dir, "FAIL_NCONV_ZERO")
        result["status"] = "FAIL_NCONV_ZERO"
        result["duration_sec"] = time.time() - start
        return result
    target_failure = target_solver_failure_status(method_params, parsed)
    if target_failure:
        write_status(method_output_dir, target_failure)
        result["status"] = target_failure
        result["duration_sec"] = time.time() - start
        return result

    write_status(method_output_dir, "PASS")
    result["duration_sec"] = time.time() - start
    return result


def process_method_run(
    case_name,
    run_name,
    eps_type,
    method_config,
    params,
    case_dir,
    root_output_dir,
    built_targets,
    args,
):
    method_output_dir = root_output_dir / run_name
    method_params = prepare_method_params(
        params, run_name, eps_type, method_output_dir, method_config
    )
    build_dir = resolve_build_dir(case_name, case_dir, method_params, args)
    ensure_clean_output(method_output_dir, preserve_run_log=args.compare_only)

    env = default_env()
    env.update(method_params.get("env", {}))

    start = time.time()
    result = new_method_result(run_name, eps_type, method_output_dir)

    if not args.compare_only:
        if not build_standard_case(case_name, method_params, build_dir, method_output_dir, env, built_targets):
            write_status(method_output_dir, "FAIL_BUILD")
            result["status"] = "FAIL_BUILD"
            result["duration_sec"] = time.time() - start
            return result

        if args.build_only:
            write_status(method_output_dir, "BUILD_ONLY")
            result["status"] = "BUILD_ONLY"
            result["duration_sec"] = time.time() - start
            return result

        run_metadata = build_run_metadata(method_params, build_dir, env)
        write_run_metadata(method_output_dir, run_metadata)
        result["run_fingerprint"] = run_metadata["fingerprint"]
        if not run_case_command(
            method_params["executable"],
            method_params["args"],
            build_dir,
            method_output_dir,
            env,
            method_params.get("mpi_processes", 1),
            method_params.get("mpi_args", []),
        ):
            write_status(method_output_dir, "FAIL_RUN")
            result["status"] = "FAIL_RUN"
            result["duration_sec"] = time.time() - start
            return result

    if args.build_only:
        write_status(method_output_dir, "BUILD_ONLY")
        result["status"] = "BUILD_ONLY"
        result["duration_sec"] = time.time() - start
        return result

    return parse_and_validate_method_output(
        method_params, method_output_dir, result, start
    )


def process_shared_st_method_runs(
    case_name,
    case_dir,
    params,
    method_configs,
    root_output_dir,
    built_targets,
    args,
):
    prepared_methods = []
    results = []
    start = time.time()
    for run_name, eps_type, method_config in method_configs:
        method_output_dir = Path(root_output_dir) / run_name
        method_params = prepare_method_params(
            params, run_name, eps_type, method_output_dir, method_config
        )
        ensure_clean_output(method_output_dir, preserve_run_log=args.compare_only)
        prepared_methods.append((run_name, eps_type, method_params))
        result = new_method_result(run_name, eps_type, method_output_dir)
        result["execution_mode"] = "single_process_shared_st"
        results.append(result)

    first_params = prepared_methods[0][2]
    build_dir = resolve_build_dir(case_name, case_dir, first_params, args)
    env = default_env()
    env.update(first_params.get("env", {}))

    if not args.compare_only:
        if not build_standard_case(
            case_name, first_params, build_dir, root_output_dir, env, built_targets
        ):
            for result in results:
                write_status(Path(result["output_dir"]), "FAIL_BUILD")
                result["status"] = "FAIL_BUILD"
                result["duration_sec"] = time.time() - start
            return results, "FAIL_BUILD"

        root_build_log = Path(root_output_dir) / "build.log"
        for _run_name, _eps_type, method_params in prepared_methods:
            (Path(method_params["output_dir"]) / "build.log").write_text(
                "shared batch build; full log: " + str(root_build_log) + "\n"
                f"BUILD_DIR={build_dir}\n",
                encoding="utf-8",
            )

        if args.build_only:
            for result in results:
                write_status(Path(result["output_dir"]), "BUILD_ONLY")
                result["status"] = "BUILD_ONLY"
                result["duration_sec"] = time.time() - start
            return results, "BUILD_ONLY"

        batch_args = build_shared_st_batch_args(params, prepared_methods)
        for index, (_run_name, _eps_type, method_params) in enumerate(prepared_methods):
            run_metadata = build_run_metadata(method_params, build_dir, env)
            run_metadata["execution_mode"] = "single_process_shared_st"
            run_metadata["batch_run_index"] = index
            run_metadata["batch_run_count"] = len(prepared_methods)
            write_run_metadata(method_params["output_dir"], run_metadata)
            results[index]["run_fingerprint"] = run_metadata["fingerprint"]

        return_code, command, batch_log = run_shared_st_batch_command(
            first_params["executable"],
            batch_args,
            build_dir,
            root_output_dir,
            env,
            first_params.get("mpi_processes", 1),
            first_params.get("mpi_args", []),
        )
        completed_indices = split_shared_st_batch_log(
            batch_log, prepared_methods, command
        )
        factor_metrics = write_shared_factorization_metrics(
            batch_log, root_output_dir, len(prepared_methods)
        )
    else:
        batch_log = Path(root_output_dir) / "shared_st_batch.log"
        completed_indices = {
            index
            for index, (_run_name, _eps_type, method_params) in enumerate(prepared_methods)
            if (Path(method_params["output_dir"]) / "run.log").exists()
        }
        factor_path = Path(root_output_dir) / "shared_factorization.json"
        factor_metrics = (
            json.loads(factor_path.read_text(encoding="utf-8"))
            if factor_path.exists()
            else {
                "execution_mode": "single_process_shared_st",
                "shared_st_setup_seconds": None,
                "mat_lu_factor_numeric_count": None,
                "factorization_verified_once": False,
                "batch_log": str(batch_log),
            }
        )
        return_code = 0 if len(completed_indices) == len(prepared_methods) else 1

    for index, (_run_name, _eps_type, method_params) in enumerate(prepared_methods):
        result = results[index]
        result["shared_st_setup_seconds"] = factor_metrics.get(
            "shared_st_setup_seconds"
        )
        result["shared_mat_lu_factor_numeric_count"] = factor_metrics.get(
            "mat_lu_factor_numeric_count"
        )
        if index not in completed_indices:
            write_status(Path(method_params["output_dir"]), "FAIL_BATCH_ABORTED")
            result["status"] = "FAIL_BATCH_ABORTED"
            result["duration_sec"] = time.time() - start
            continue
        results[index] = parse_and_validate_method_output(
            method_params, Path(method_params["output_dir"]), result, start
        )

    if return_code != 0:
        batch_status = "FAIL_RUN"
    elif not factor_metrics.get("factorization_verified_once", False):
        batch_status = "FAIL_SHARED_ST_FACTORIZATION"
    else:
        batch_status = "PASS"
    return results, batch_status


def resolve_multi_method_baseline_name(params, method_configs):
    """Pick baseline run name for multi-method compare.

    Preference:
    1. compare.baseline_run when set
    2. first eps_types entry whose eps_type is krylovschur
    3. default BASELINE_METHOD ("krylovschur"), which may be loaded from cache
    """
    configured = params.get("compare", {}).get("baseline_run")
    if configured:
        return configured
    for run_name, eps_type, _ in method_configs:
        if eps_type == BASELINE_METHOD:
            return run_name
    return BASELINE_METHOD


def baseline_run_in_configs(method_configs, baseline_run_name):
    return any(run_name == baseline_run_name for run_name, _, _ in method_configs)


def load_cached_baseline_result(
    root_output_dir,
    run_name,
    params,
    case_name,
    case_dir,
    runner_args,
    eps_type=None,
):
    """Reuse a baseline only when its complete run fingerprint still matches."""
    method_output_dir = Path(root_output_dir) / run_name
    eigs_csv = method_output_dir / "eigs.csv"
    if not method_output_dir.is_dir() or not eigs_csv.exists():
        return None
    if not load_eigs_csv(eigs_csv):
        return None

    status_path = method_output_dir / "status.txt"
    if status_path.exists() and status_path.read_text(encoding="utf-8").strip() != "PASS":
        return None

    parsed = {}
    parsed_path = method_output_dir / "parsed.json"
    if parsed_path.exists():
        try:
            parsed = json.loads(parsed_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            parsed = {}
    elif (method_output_dir / "run.log").exists() and params.get("parser", {}).get("kind"):
        try:
            resolved_eps = eps_type or (
                BASELINE_METHOD if run_name == BASELINE_METHOD else run_name
            )
            method_params = prepare_method_params(
                params, run_name, resolved_eps, method_output_dir, {"args": []}
            )
            parsed = parse_standard_output(method_params, method_output_dir)
        except Exception:
            parsed = {}

    resolved_eps = (
        eps_type
        or parsed.get("requested_eps_type")
        or parsed.get("active_eps_type")
        or (BASELINE_METHOD if run_name == BASELINE_METHOD else run_name)
    )
    method_params = prepare_method_params(
        params, run_name, resolved_eps, method_output_dir, {"args": []}
    )
    metadata_path = method_output_dir / "run_metadata.json"
    if not metadata_path.exists():
        return None
    try:
        stored_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    build_dir = resolve_build_dir(case_name, case_dir, method_params, runner_args)
    env = default_env()
    env.update(method_params.get("env", {}))
    expected_metadata = build_run_metadata(method_params, build_dir, env)
    if stored_metadata.get("fingerprint") != expected_metadata.get("fingerprint"):
        return None

    result = {
        "method": run_name,
        "run_name": run_name,
        "eps_type": resolved_eps,
        "status": "PASS",
        "duration_sec": 0.0,
        "output_dir": str(method_output_dir),
        "eigs_csv": str(eigs_csv),
        "cached_baseline": True,
        "run_fingerprint": stored_metadata["fingerprint"],
        "iterations": parsed.get("iterations"),
        "nconv": parsed.get("nconv"),
        "b_orth_err": parsed.get("b_orth_err"),
        "epssolve_seconds": parsed.get("epssolve_seconds"),
        "epssetup_seconds": parsed.get("epssetup_seconds"),
        "eps_iteration_seconds": parsed.get("eps_iteration_seconds"),
        "run_wall_time_sec": parsed.get("run_wall_time_sec"),
        "problem_type": parsed.get("problem_type"),
        "requested_eps_type": parsed.get("requested_eps_type") or resolved_eps,
        "active_eps_type": parsed.get("active_eps_type") or resolved_eps,
        "max_true_residual": parsed.get("max_true_residual"),
        "compare_count": method_compare_count(method_params),
        "check_nconv_min": method_params.get("compare", {}).get("check_nconv_min"),
        "max_true_abs_residual": parsed.get("max_true_abs_residual"),
        "max_backward_residual": parsed.get("max_backward_residual"),
        "max_true_residual_source": parsed.get("max_true_residual_source"),
        "jlanczos_restart_count": parsed.get("jlanczos_restart_count"),
        "bjlanczos_restart_count": parsed.get("bjlanczos_restart_count"),
        "bjlanczos_keep_basis_q_count": parsed.get(
            "bjlanczos_keep_basis_q_count"
        ),
        "bjlanczos_tail_residual_restart_count": parsed.get(
            "bjlanczos_tail_residual_restart_count"
        ),
        "bjlanczos_residual_order_valid": parsed.get("bjlanczos_residual_order_valid"),
        "memory_rss_peak_mib": parsed.get("memory_rss_peak_mib"),
        "memory_petsc_malloc_peak_mib": parsed.get("memory_petsc_malloc_peak_mib"),
        "basis_dim_max": parsed.get("basis_dim_max"),
        "op_apply_count": parsed.get("op_apply_count"),
        "op_apply_count_source": parsed.get("op_apply_count_source"),
        "st_apply_count": parsed.get("st_apply_count"),
        "st_apply_count_source": parsed.get("st_apply_count_source"),
        "nconv_vs_op_apply_count": parsed.get("nconv_vs_op_apply_count"),
        "direct_st_apply_count": parsed.get("direct_st_apply_count"),
        "block_st_apply_calls": parsed.get("block_st_apply_calls"),
        "block_st_apply_rhs_count": parsed.get("block_st_apply_rhs_count"),
        "bv_matmult_count": parsed.get("bv_matmult_count"),
        "total_st_operator_apply": parsed.get("total_st_operator_apply"),
        "operator_residual_count": parsed.get("operator_residual_count"),
        "expansion_rhs_count": parsed.get("expansion_rhs_count"),
        "ritz_transform_rhs_count": parsed.get("ritz_transform_rhs_count"),
        "restart_rhs_count": parsed.get("restart_rhs_count"),
        "bjlanczos_signature_max_diag_err_ds": parsed.get(
            "bjlanczos_signature_max_diag_err_ds"
        ),
        "bjlanczos_signature_max_diag_err_bv": parsed.get(
            "bjlanczos_signature_max_diag_err_bv"
        ),
        "bjlanczos_signature_max_offdiag": parsed.get(
            "bjlanczos_signature_max_offdiag"
        ),
        "bjlanczos_signature_max_ds_bv": parsed.get(
            "bjlanczos_signature_max_ds_bv"
        ),
    }
    if result["nconv"] is None:
        result["nconv"] = len(load_eigs_csv(eigs_csv))
    derive_work_metrics(result, method_params)
    return result


def compare_method_results(params, method_results):
    compare_cfg = params.get("compare", {})
    configured_baseline = compare_cfg.get("baseline_run")
    if configured_baseline:
        baseline = next((result for result in method_results if result.get("method") == configured_baseline), None)
    else:
        baseline = next(
            (
                result
                for result in method_results
                if result.get("eps_type", result.get("method")) == BASELINE_METHOD
            ),
            None,
        )
    baseline_method = baseline["method"] if baseline else BASELINE_METHOD
    abs_tol = float(compare_cfg.get("eig_abs_tol", 1e-8))
    rel_tol = float(compare_cfg.get("eig_rel_tol", 1e-8))
    nconv_min = compare_cfg.get("check_nconv_min")
    compare = {
        "efficiency_summary": None,
        "generated_at": now_timestamp(),
        "baseline_method": baseline_method,
        "baseline_run_name": baseline_method,
        "baseline_eps_type": baseline.get("eps_type") if baseline else BASELINE_METHOD,
        "status": "pass",
        "compare_count": method_compare_count(params),
        "methods": method_results,
        "comparisons": {},
        "eig_abs_tol": abs_tol,
        "eig_rel_tol": rel_tol,
        "check_nconv_min": nconv_min,
    }

    if not baseline or baseline.get("status") != "PASS":
        compare["status"] = "fail"
        compare["reason"] = "baseline_failed"
        compare["efficiency_summary"] = build_efficiency_summary(
            method_results, compare["comparisons"], baseline_method
        )
        return compare

    baseline_values = load_eigs_csv(baseline["eigs_csv"])
    if not baseline_values:
        compare["status"] = "fail"
        compare["reason"] = "baseline_eigs_missing"
        compare["efficiency_summary"] = build_efficiency_summary(
            method_results, compare["comparisons"], baseline_method
        )
        return compare
    if nconv_min is not None and int(baseline.get("nconv") or 0) < int(nconv_min):
        compare["status"] = "fail"
        compare["reason"] = "baseline_nconv_below_min"
        compare["efficiency_summary"] = build_efficiency_summary(
            method_results, compare["comparisons"], baseline_method
        )
        return compare

    for result in method_results:
        method = result["method"]
        if method == baseline_method:
            continue
        method_compare_count_value = int(result.get("compare_count") or compare["compare_count"])
        method_nconv_min = result.get("check_nconv_min", nconv_min)
        method_values = load_eigs_csv(result["eigs_csv"])
        item = compare_method_eigs(
            baseline_values,
            method_values,
            method_compare_count_value,
            abs_tol,
            rel_tol,
        )
        item["nconv_min_pass"] = (
            method_nconv_min is None or int(result.get("nconv") or 0) >= int(method_nconv_min)
        )
        item["status"] = (
            "pass"
            if result.get("status") == "PASS"
            and item["enough_values"]
            and item["all_within_tolerance"]
            and item["nconv_min_pass"]
            else "fail"
        )
        item["method_status"] = result.get("status")
        item["eps_type"] = result.get("eps_type", method)
        compare["comparisons"][method] = item
        if item["status"] != "pass":
            compare["status"] = "fail"

    compare["efficiency_summary"] = build_efficiency_summary(
        method_results, compare["comparisons"], baseline_method
    )
    compare.update(build_efficiency_report(method_results, compare["comparisons"]))
    return compare


def process_multi_method_case(case_name, case_dir, params, method_configs, built_targets, args):
    root_output_dir = Path(params.get("output_dir", str(case_dir / "output")))
    root_output_dir.mkdir(parents=True, exist_ok=True)
    ensure_clean_output(root_output_dir, preserve_run_log=False)
    try:
        shared_st = shared_st_factorization_enabled(params)
    except ValueError as exc:
        write_status(root_output_dir, "FAIL_SHARED_ST_CONFIG")
        return {
            "case_name": case_name,
            "status": "FAIL_SHARED_ST_CONFIG",
            "duration_sec": 0.0,
            "methods": [],
            "reason": str(exc),
        }
    for name in ("compare_methods.json", "efficiency.json", "status.txt"):
        target = root_output_dir / name
        if target.exists():
            target.unlink()
    if shared_st and not args.compare_only:
        for name in ("shared_st_batch.log", "shared_factorization.json"):
            target = root_output_dir / name
            if target.exists():
                target.unlink()

    start = time.time()
    method_results = []
    batch_status = None
    if shared_st:
        config_error = validate_shared_st_configuration(params, method_configs)
        if config_error:
            write_status(root_output_dir, "FAIL_SHARED_ST_CONFIG")
            return {
                "case_name": case_name,
                "status": "FAIL_SHARED_ST_CONFIG",
                "duration_sec": time.time() - start,
                "methods": [],
                "reason": config_error,
            }
    baseline_run_name = resolve_multi_method_baseline_name(params, method_configs)
    if not args.build_only and not baseline_run_in_configs(method_configs, baseline_run_name):
        cached_baseline = load_cached_baseline_result(
            root_output_dir,
            baseline_run_name,
            params,
            case_name,
            case_dir,
            args,
        )
        if cached_baseline is None:
            write_status(root_output_dir, "FAIL_BASELINE")
            return {
                "case_name": case_name,
                "status": "FAIL_BASELINE",
                "duration_sec": time.time() - start,
                "methods": [],
                "reason": (
                    f"baseline '{baseline_run_name}' is not listed in eps_types and "
                    f"no reusable PASS result found under {root_output_dir / baseline_run_name} "
                    "(requires PASS eigs plus an exact command/binary/library/matrix fingerprint)"
                ),
            }
        method_results.append(cached_baseline)

    if shared_st:
        shared_results, batch_status = process_shared_st_method_runs(
            case_name,
            case_dir,
            params,
            method_configs,
            root_output_dir,
            built_targets,
            args,
        )
        method_results.extend(shared_results)
    else:
        for run_name, eps_type, method_config in method_configs:
            method_results.append(
                process_method_run(
                    case_name,
                    run_name,
                    eps_type,
                    method_config,
                    params,
                    case_dir,
                    root_output_dir,
                    built_targets,
                    args,
                )
            )

    if args.build_only:
        status = "BUILD_ONLY" if all(result["status"] == "BUILD_ONLY" for result in method_results) else "FAIL_BUILD"
        write_status(root_output_dir, status)
        return {
            "case_name": case_name,
            "status": status,
            "duration_sec": time.time() - start,
            "methods": method_results,
        }

    compare = compare_method_results(params, method_results)
    (root_output_dir / "compare_methods.json").write_text(json.dumps(compare, indent=2), encoding="utf-8")
    if args.efficiency:
        efficiency = build_efficiency_ratio_report(
            method_results,
            compare.get("comparisons", {}),
            compare["baseline_method"],
        )
        (root_output_dir / "efficiency.json").write_text(json.dumps(efficiency, indent=2), encoding="utf-8")

    if baseline_run_name and (
        not method_results or method_results[0].get("method") != baseline_run_name
    ):
        status = "FAIL_BASELINE"
    elif compare["status"] != "pass" and compare.get("reason", "").startswith("baseline"):
        status = "FAIL_BASELINE"
    elif batch_status not in (None, "PASS"):
        status = batch_status
    elif compare["status"] != "pass" or any(result["status"] != "PASS" for result in method_results):
        status = "FAIL_METHOD_COMPARE"
    else:
        status = "PASS"

    write_status(root_output_dir, status)
    return {
        "case_name": case_name,
        "status": status,
        "duration_sec": time.time() - start,
        "methods": method_results,
        "method_compare_status": compare["status"],
    }


def process_case(case_name, built_targets, args):
    case_dir = CASE_ROOT / case_name
    if not case_dir.is_dir():
        return {"case_name": case_name, "status": "FAIL_MISSING_CASE", "duration_sec": 0.0}

    params = load_case_parameters(case_dir)
    method_configs = load_eps_type_configs(params)

    if "build_target" not in params:
        return run_legacy_case(case_name, case_dir, params, built_targets, args)

    if method_configs:
        return process_multi_method_case(case_name, case_dir, params, method_configs, built_targets, args)

    output_dir = Path(params.get("output_dir", str(case_dir / "output")))
    build_dir = resolve_build_dir(case_name, case_dir, params, args)
    ensure_clean_output(output_dir, preserve_run_log=args.compare_only)

    env = default_env()
    env.update(params.get("env", {}))

    start = time.time()
    case_result = {
        "case_name": case_name,
        "status": "PASS",
        "duration_sec": 0.0,
    }

    if not args.compare_only:
        if not build_standard_case(case_name, params, build_dir, output_dir, env, built_targets):
            write_status(output_dir, "FAIL_BUILD")
            case_result["status"] = "FAIL_BUILD"
            case_result["duration_sec"] = time.time() - start
            return case_result

        if not args.build_only:
            run_metadata = build_run_metadata(params, build_dir, env)
            write_run_metadata(output_dir, run_metadata)
            case_result["run_fingerprint"] = run_metadata["fingerprint"]
            if not run_case_command(
                params["executable"],
                params["args"],
                build_dir,
                output_dir,
                env,
                params.get("mpi_processes", 1),
                params.get("mpi_args", []),
            ):
                write_status(output_dir, "FAIL_RUN")
                case_result["status"] = "FAIL_RUN"
                case_result["duration_sec"] = time.time() - start
                return case_result

    if args.build_only:
        write_status(output_dir, "BUILD_ONLY")
        case_result["status"] = "BUILD_ONLY"
        case_result["duration_sec"] = time.time() - start
        return case_result

    try:
        parsed = parse_standard_output(params, output_dir)
    except Exception as exc:
        (output_dir / "parsed.json").write_text(json.dumps({"status": "error", "message": str(exc)}, indent=2), encoding="utf-8")
        write_status(output_dir, "FAIL_PARSE")
        case_result["status"] = "FAIL_PARSE"
        case_result["duration_sec"] = time.time() - start
        return case_result

    case_result["iterations"] = parsed.get("iterations")
    case_result["nconv"] = parsed.get("nconv")
    case_result["b_orth_err"] = parsed.get("b_orth_err")

    # Treat non-convergence as a hard regression failure even when compare is disabled.
    if nconv_failed(parsed):
        write_status(output_dir, "FAIL_NCONV_ZERO")
        case_result["status"] = "FAIL_NCONV_ZERO"
        case_result["duration_sec"] = time.time() - start
        return case_result
    target_failure = target_solver_failure_status(params, parsed)
    if target_failure:
        write_status(output_dir, target_failure)
        case_result["status"] = target_failure
        case_result["duration_sec"] = time.time() - start
        return case_result

    compare_enabled = args.compare_only or args.enable_compare
    if not compare_enabled:
        write_status(output_dir, "PASS")
        case_result["duration_sec"] = time.time() - start
        return case_result

    ref_data = json.loads(Path(params["reference"]["file"]).read_text(encoding="utf-8"))
    compare = compare_results(parsed, ref_data, params)
    (output_dir / "compare.json").write_text(json.dumps(compare, indent=2), encoding="utf-8")
    if compare["status"] != "pass":
        write_status(output_dir, "FAIL_COMPARE")
        case_result["status"] = "FAIL_COMPARE"
    else:
        write_status(output_dir, "PASS")

    case_result["duration_sec"] = time.time() - start
    return case_result


def append_summary(log_path, result):
    timestamp = now_timestamp()
    line = (
        f"timestamp={timestamp} | "
        f'{result["case_name"]} | {result["status"]} | '
        f'iterations={fmt_field(result.get("iterations"))} | '
        f'nconv={fmt_field(result.get("nconv"))} | '
        f'b_orth={fmt_field(result.get("b_orth_err"))} | '
        f'time={result["duration_sec"]:.2f}s'
    )
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        for method_result in result.get("methods", []):
            stream.write(
                f"timestamp={timestamp} | "
                f'{result["case_name"]}/{method_result["method"]} | {method_result["status"]} | '
                f'eps_type={fmt_field(method_result.get("eps_type"))} | '
                f'iterations={fmt_field(method_result.get("iterations"))} | '
                f'op_apply={fmt_field(method_result.get("op_apply_count"))} | '
                f'nconv={fmt_field(method_result.get("nconv"))} | '
                f'epssolve={fmt_seconds(method_result.get("epssolve_seconds"))} | '
                f'time={method_result["duration_sec"]:.2f}s | '
                f'problem_type={fmt_field(method_result.get("problem_type"))}\n'
            )


def status_label(status):
    if status == "PASS":
        return colorize(status, ANSI_GREEN)
    if status.startswith("FAIL"):
        return colorize(status, ANSI_RED)
    if status == "BUILD_ONLY":
        return colorize(status, ANSI_YELLOW)
    return status


def print_case_start(index, total, case_name):
    prefix = colorize(f"[{index}/{total}]", ANSI_BLUE)
    print(f"{prefix} running case: {case_name}", flush=True)


def print_case_result(result):
    line = (
        f'{result["case_name"]} | {status_label(result["status"])} | '
        f'iterations={fmt_field(result.get("iterations"))} | '
        f'nconv={fmt_field(result.get("nconv"))} | '
        f'b_orth={fmt_field(result.get("b_orth_err"))} | '
        f'time={result["duration_sec"]:.2f}s'
    )
    print(line, flush=True)
    for method_result in result.get("methods", []):
        method_line = (
            f'  {method_result["method"]} | {status_label(method_result["status"])} | '
            f'eps_type={fmt_field(method_result.get("eps_type"))} | '
            f'iterations={fmt_field(method_result.get("iterations"))} | '
            f'op_apply={fmt_field(method_result.get("op_apply_count"))} | '
            f'STApply={fmt_field(method_result.get("st_apply_count"))} | '
            f'nconv={fmt_field(method_result.get("nconv"))} | '
            f'epssolve={fmt_seconds(method_result.get("epssolve_seconds"))} | '
            f'problem_type={fmt_field(method_result.get("problem_type"))} | '
            f'time={method_result["duration_sec"]:.2f}s'
        )
        print(method_line, flush=True)


def print_summary(total, failures):
    passed = total - failures
    total_text = colorize(f"PASS={passed}", ANSI_GREEN if passed else ANSI_RESET)
    fail_text = colorize(f"FAIL={failures}", ANSI_RED if failures else ANSI_GREEN)
    print(f"SUMMARY | TOTAL={total} | {total_text} | {fail_text}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run case-based regression tests for My_jlancozs.")
    parser.add_argument("--list", default=str(DEFAULT_LIST), help="Case list file")
    parser.add_argument("--case", help="Run a single case by name")
    parser.add_argument("--build-root", default=str(BUILD_ROOT), help="Root directory for out-of-tree builds")
    parser.add_argument("--build-only", action="store_true", help="Only build the requested targets")
    parser.add_argument(
        "--enable-compare",
        action="store_true",
        help="Enable parse/compare against reference after run (disabled by default).",
    )
    parser.add_argument("--compare-only", action="store_true", help="Skip build and run, only parse/compare existing logs")
    parser.add_argument(
        "-efficiency",
        "--efficiency",
        action="store_true",
        help="Write output/efficiency.json with per-eps-type efficiency ratios.",
    )
    parser.add_argument(
        "--allow-restricted-runtime",
        action="store_true",
        help="Bypass host runtime precheck (not recommended).",
    )
    args = parser.parse_args()

    try:
        enforce_host_runtime(args)
    except RuntimeError as exc:
        print(f"RUNTIME_CHECK_FAIL | {exc}", flush=True)
        return 2

    if args.case:
        cases = [args.case]
    else:
        cases = load_case_list(args.list)

    RESULT_LOG.write_text("", encoding="utf-8")
    built_targets = set()
    failures = 0

    total_cases = len(cases)

    for index, case_name in enumerate(cases, start=1):
        print_case_start(index, total_cases, case_name)
        result = process_case(case_name, built_targets, args)
        append_summary(RESULT_LOG, result)
        print_case_result(result)
        if result["status"] not in ("PASS", "BUILD_ONLY"):
            failures += 1

    with RESULT_LOG.open("a", encoding="utf-8") as stream:
        stream.write(f"timestamp={now_timestamp()} | TOTAL={len(cases)} FAIL={failures}\n")

    print_summary(total_cases, failures)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
