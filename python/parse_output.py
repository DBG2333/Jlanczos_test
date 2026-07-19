#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path


FLOAT_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _parse_complex_pair(text):
    match = re.match(rf"^\s*({FLOAT_RE})\s*([+-])\s*({FLOAT_RE})\s*i\s*$", text)
    if match:
        real = float(match.group(1))
        imag = float(match.group(3))
        if match.group(2) == "-":
            imag = -imag
        return real, imag
    match = re.match(rf"^\s*({FLOAT_RE})\s*$", text)
    if match:
        return float(match.group(1)), 0.0
    raise ValueError(f"Could not parse complex value from: {text!r}")


def parse_eps_ghiep_log(log_text):
    iterations = None
    nconv = None
    values = []

    iter_match = re.search(r"EPS iterations:\s*(\d+)", log_text)
    if iter_match:
        iterations = int(iter_match.group(1))
    else:
        iter_match = re.search(r"完成:\s*迭代=(\d+)\s+收敛=(\d+)", log_text)
        if iter_match:
            iterations = int(iter_match.group(1))

    nconv_match = re.search(r"Number of converged eigenpairs:\s*(\d+)", log_text)
    if nconv_match:
        nconv = int(nconv_match.group(1))
    else:
        nconv_match = re.search(r"完成:\s*迭代=(\d+)\s+收敛=(\d+)", log_text)
        if nconv_match:
            nconv = int(nconv_match.group(2))

    eig_pat = re.compile(
        rf"lambda_(\d+)\s*=\s*({FLOAT_RE}\s*[+-]\s*{FLOAT_RE}\s*i)\s+relerr=({FLOAT_RE})"
    )
    for line in log_text.splitlines():
        match = eig_pat.search(line)
        if not match:
            continue
        real, imag = _parse_complex_pair(match.group(2))
        values.append(
            {
                "index": int(match.group(1)),
                "real": real,
                "imag": imag,
                "error": float(match.group(3)),
                "error_kind": "relerr",
            }
        )

    return {
        "status": "ok",
        "parser_kind": "eps_ghiep_log",
        "iterations": iterations,
        "nconv": nconv,
        "ritz_values": values,
    }


def parse_eps_inverse_log(log_text):
    iterations = None
    nconv = None
    values = []

    iter_match = re.search(r"EPS iterations:\s*(\d+)", log_text)
    if iter_match:
        iterations = int(iter_match.group(1))

    nconv_match = re.search(r"Number of converged eigenpairs:\s*(\d+)", log_text)
    if nconv_match:
        nconv = int(nconv_match.group(1))

    eig_pat = re.compile(
        rf"1/lambda_(\d+)\s*=\s*({FLOAT_RE}\s*[+-]\s*{FLOAT_RE}\s*i)"
    )
    for line in log_text.splitlines():
        match = eig_pat.search(line)
        if not match:
            continue
        real, imag = _parse_complex_pair(match.group(2))
        values.append(
            {
                "index": int(match.group(1)),
                "real": real,
                "imag": imag,
            }
        )

    return {
        "status": "ok",
        "parser_kind": "eps_inverse_log",
        "iterations": iterations,
        "nconv": nconv,
        "ritz_values": values,
    }


def parse_structured_smoke_log(log_text):
    iter_match = re.search(r"EPS iterations:\s*(\d+)", log_text)
    nconv_match = re.search(r"Number of converged eigenpairs:\s*(\d+)", log_text)
    load_match = re.search(r"matrix loading duration:\s*({})".format(FLOAT_RE), log_text)
    solve_match = re.search(r"EPSSolve duration:\s*({})".format(FLOAT_RE), log_text)
    nconv_history = [int(match.group(1)) for match in re.finditer(r"^nconv=(\d+)", log_text, re.MULTILINE)]
    restart_pat = re.compile(
        rf"^jlanczos_restart iter=(\d+)\s+mode=(\w+)\s+nconv=(\d+)\s+l_new=(\d+)\s+col=(\d+)\s+candidate=(-?\d+)\s+shift=(\d+)\s+stagnant=(\d+)\s+abs_cos_prev=({FLOAT_RE})\s+residual_norm=({FLOAT_RE})\s+rotated=(\d+)\s+random=(\d+)(?:\s+restart_steps=(\d+)\s+effective_steps=(\d+)\s+base_col=(\d+)\s+end_col=(\d+))?",
        re.MULTILINE,
    )
    restart_history = [
        {
            "iter": int(match.group(1)),
            "mode": match.group(2),
            "nconv": int(match.group(3)),
            "l_new": int(match.group(4)),
            "col": int(match.group(5)),
            "candidate": int(match.group(6)),
            "shift": int(match.group(7)),
            "stagnant": int(match.group(8)),
            "abs_cos_prev": float(match.group(9)),
            "residual_norm": float(match.group(10)),
            "rotated": bool(int(match.group(11))),
            "random": bool(int(match.group(12))),
            "restart_steps": int(match.group(13)) if match.group(13) is not None else None,
            "effective_steps": int(match.group(14)) if match.group(14) is not None else None,
            "base_col": int(match.group(15)) if match.group(15) is not None else None,
            "end_col": int(match.group(16)) if match.group(16) is not None else None,
        }
        for match in restart_pat.finditer(log_text)
    ]
    return {
        "status": "ok",
        "parser_kind": "structured_smoke_log",
        "iterations": int(iter_match.group(1)) if iter_match else None,
        "nconv": int(nconv_match.group(1)) if nconv_match else None,
        "nconv_history": nconv_history,
        "jlanczos_restart_history": restart_history,
        "matrix_loaded": "matrix dir:" in log_text and "operator A type:" in log_text,
        "matrix_loading_seconds": float(load_match.group(1)) if load_match else None,
        "epssolve_seconds": float(solve_match.group(1)) if solve_match else None,
    }


def parse_block_jlanczos_log(log_text):
    header_pat = re.compile(
        rf"BLOCK_JLANCZOS subspace=(\d+)\s+active_block=(\d+)\s+b_orth_err=({FLOAT_RE})\s+nconv_small=(\d+)"
    )
    ritz_pat = re.compile(
        rf"ritz_(\d+)\s*=\s*({FLOAT_RE}\s*[+-]\s*{FLOAT_RE}\s*i)\s+residual=({FLOAT_RE})"
    )
    breakdown_pat = re.compile(r"BLOCK_JLANCZOS breakdown after subspace=(\d+)")

    history = []
    current = None
    breakdown = None
    for line in log_text.splitlines():
        header = header_pat.search(line)
        if header:
            current = {
                "subspace_dim": int(header.group(1)),
                "active_block": int(header.group(2)),
                "b_orth_err": float(header.group(3)),
                "nconv": int(header.group(4)),
                "ritz_values": [],
            }
            history.append(current)
            continue

        ritz = ritz_pat.search(line)
        if ritz and current is not None:
            real, imag = _parse_complex_pair(ritz.group(2))
            current["ritz_values"].append(
                {
                    "index": int(ritz.group(1)),
                    "real": real,
                    "imag": imag,
                    "residual": float(ritz.group(3)),
                }
            )
            continue

        breakdown_match = breakdown_pat.search(line)
        if breakdown_match:
            breakdown = int(breakdown_match.group(1))

    if not history:
        raise ValueError("No BLOCK_JLANCZOS subspace records were found in the log")

    final = history[-1]
    return {
        "status": "ok",
        "parser_kind": "block_jlanczos_log",
        "iterations": len(history),
        "nconv": final["nconv"],
        "subspace_dim": final["subspace_dim"],
        "b_orth_err": final["b_orth_err"],
        "ritz_values": final["ritz_values"],
        "history": history,
        "breakdown_subspace": breakdown,
    }


def parse_log(kind, log_path):
    log_text = Path(log_path).read_text(encoding="utf-8")
    if kind == "eps_ghiep_log":
        return parse_eps_ghiep_log(log_text)
    if kind == "eps_inverse_log":
        return parse_eps_inverse_log(log_text)
    if kind == "structured_smoke_log":
        return parse_structured_smoke_log(log_text)
    if kind == "block_jlanczos_log":
        return parse_block_jlanczos_log(log_text)
    raise ValueError(f"Unsupported parser kind: {kind}")


def main():
    parser = argparse.ArgumentParser(description="Parse My_jlancozs solver logs into JSON.")
    parser.add_argument("--kind", required=True, help="Parser kind, e.g. eps_ghiep_log, eps_inverse_log, or block_jlanczos_log")
    parser.add_argument("--log", required=True, help="Path to the raw log file")
    parser.add_argument("--out", required=True, help="Path to the parsed JSON output")
    args = parser.parse_args()

    parsed = parse_log(args.kind, args.log)
    Path(args.out).write_text(json.dumps(parsed, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
