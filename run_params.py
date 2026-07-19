#!/usr/bin/env python3
"""Bundle launcher: read parameters.json and run jlanczos_direct (no PETSc install needed)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


BUNDLE_ROOT = Path(__file__).resolve().parent
PYTHON_DIR = BUNDLE_ROOT / "python"
RUNTIME_LIB = BUNDLE_ROOT / "runtime" / "lib"
BINARY = BUNDLE_ROOT / "bin" / "jlanczos_direct"


def _ensure_runtime_env(env: dict) -> dict:
    lib = str(RUNTIME_LIB)
    parts = []
    for item in [lib] + (env.get("LD_LIBRARY_PATH") or "").split(":"):
        if item and item not in parts:
            parts.append(item)
    env["LD_LIBRARY_PATH"] = ":".join(parts)
    # Avoid leaking packager-host PETSc paths into the target environment.
    for key in ("PETSC_DIR", "PETSC_ARCH", "SLEPC_DIR"):
        val = env.get(key, "")
        if val.startswith("/home/slepc/") or key not in env:
            env.pop(key, None)
    env.pop("PETSC_OPTIONS", None)
    return env


def _have_shared_lib(name: str) -> bool:
    import ctypes.util

    return ctypes.util.find_library(name.removeprefix("lib").split(".so")[0]) is not None or any(
        Path(p).exists()
        for p in (
            Path("/lib/x86_64-linux-gnu") / name,
            Path("/usr/lib/x86_64-linux-gnu") / name,
            Path("/lib64") / name,
        )
    )


def run_smoke(env: dict, params: dict, binary: Path, build_dir: Path, rr) -> int:
    """Run until matrices are loaded, then stop. Verifies relocatable libs + I/O."""
    import re
    import subprocess

    matrix_dir = params.get("matrix_dir")
    smoke_args = [
        str(binary),
        "-n", "1008000",
        "-mat_dir", str(matrix_dir),
        "-nev", "1",
        "-ncv", "4",
        "-mpd", "4",
        "-print_eigs", "0",
        "-use_cuda", "1",
        "-use_gpu_aware_mpi", "0",
        "-eps_max_it", "1",
        "-eps_type", "krylovschur",
        "-st_type", "shift",
        "-st_shift", "0.0",
        "-st_matmode", "copy",
        "-st_ksp_type", "preonly",
        "-st_pc_type", "lu",
        "-st_pc_factor_mat_solver_type", "mumps",
    ]
    # Prefer single rank for a quick I/O + link check; factorization may be killed by timeout.
    cmd = ["mpiexec", "-n", "1"] + smoke_args
    log_path = BUNDLE_ROOT / "output" / "smoke.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("SMOKE CMD:", " ".join(cmd))
    ok_markers = [
        r"matrix dir:",
        r"matrix loading duration:",
        r"operator A type:",
        r"operator B type:",
    ]
    with log_path.open("w", encoding="utf-8") as stream:
        stream.write("SMOKE_START\n")
        stream.write("CMD: " + " ".join(cmd) + "\n\n")
        stream.flush()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(BUNDLE_ROOT),
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except OSError as exc:
            print(f"SMOKE FAILED: cannot launch: {exc}", file=sys.stderr)
            return 4

        import time

        deadline = time.time() + 120
        early_stop = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            # Flush is handled by child; re-read log for success markers.
            stream.flush()
            text_now = log_path.read_text(encoding="utf-8", errors="replace")
            if re.search(r"PETSC ERROR|error while loading shared libraries", text_now):
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                break
            found_now = sum(1 for p in ok_markers if re.search(p, text_now))
            if found_now >= 3:
                early_stop = True
                stream.write(
                    "\nSMOKE_EARLY_STOP: matrix load markers found; "
                    "killing before long ST factorization\n"
                )
                stream.flush()
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                break
            time.sleep(1.0)
        else:
            if proc.poll() is None:
                stream.write("\nSMOKE_TIMEOUT: stopped after 120s\n")
                stream.flush()
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    text = log_path.read_text(encoding="utf-8", errors="replace")
    found = [p for p in ok_markers if re.search(p, text)]
    bad = bool(re.search(r"PETSC ERROR|not found|error while loading shared libraries", text))
    print(f"smoke_log: {log_path}")
    print(f"markers_found: {len(found)}/{len(ok_markers)} -> {found}")
    print(f"early_stop: {early_stop}")
    if bad:
        print("SMOKE FAILED: error markers in log", file=sys.stderr)
        return 4
    if len(found) < 3:
        print("SMOKE FAILED: matrix load markers incomplete", file=sys.stderr)
        return 4
    print("SMOKE OK: bundled binary loaded matrices")
    return 0


def run_preflight(require_cuda: bool = True) -> list[str]:
    """Return a list of human-readable problems; empty means OK."""
    import shutil
    import subprocess

    problems = []
    if not BINARY.exists():
        problems.append(f"missing binary: {BINARY}")
    for name in ("K", "C", "M", "K.info", "C.info", "M.info"):
        if not (BUNDLE_ROOT / "matrix" / name).exists():
            problems.append(f"missing matrix file: matrix/{name}")
    if not RUNTIME_LIB.is_dir():
        problems.append(f"missing runtime lib dir: {RUNTIME_LIB}")

    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
    if not mpiexec:
        problems.append("mpiexec/mpirun not found in PATH (need OpenMPI 4.x)")
    else:
        try:
            ver = subprocess.run(
                [mpiexec, "--version"],
                capture_output=True,
                text=True,
                check=False,
            )
            text = (ver.stdout or "") + (ver.stderr or "")
            if "OpenMPI" not in text and "Open RTE" not in text and "OpenRTE" not in text and "mpirun" not in text.lower():
                # still usable; just note
                pass
        except OSError as exc:
            problems.append(f"failed to execute mpiexec: {exc}")

    # MPI / gfortran are intentionally not bundled.
    if not _have_shared_lib("libmpi.so.40") and not Path("/lib/x86_64-linux-gnu/libmpi.so.40").exists():
        # find_library looks for 'mpi' -> libmpi.so; also check soname file
        if not any(Path(p).exists() for p in (
            "/lib/x86_64-linux-gnu/libmpi.so.40",
            "/usr/lib/x86_64-linux-gnu/libmpi.so.40",
        )):
            problems.append("libmpi.so.40 not found (install OpenMPI 4.x development/runtime libs)")
    if not any(Path(p).exists() for p in (
        "/lib/x86_64-linux-gnu/libgfortran.so.5",
        "/usr/lib/x86_64-linux-gnu/libgfortran.so.5",
    )):
        problems.append("libgfortran.so.5 not found (install gfortran runtime, e.g. libgfortran5)")

    # ldd against the binary using RUNPATH ($ORIGIN) — do not rely on host PETSc paths
    try:
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        ldd = subprocess.run(
            ["ldd", str(BINARY)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        out = (ldd.stdout or "") + (ldd.stderr or "")
        if "not found" in out:
            missing = [ln.strip() for ln in out.splitlines() if "not found" in ln]
            problems.append("ldd reports missing libs:\n  " + "\n  ".join(missing[:12]))
        # Ensure petsc/slepc resolve inside the bundle, not packager absolute paths
        for key in ("libpetsc.so", "libslepc.so"):
            for ln in out.splitlines():
                if key in ln and "=>" in ln and "patch_all" not in ln and "runtime/lib" not in ln and "not found" not in ln:
                    # allow if path contains BUNDLE_ROOT
                    if str(BUNDLE_ROOT) not in ln:
                        problems.append(f"{key} resolves outside bundle: {ln.strip()}")
                    break
    except OSError as exc:
        problems.append(f"ldd failed: {exc}")

    if require_cuda:
        nvidia = shutil.which("nvidia-smi")
        if not nvidia:
            problems.append("nvidia-smi not found (NVIDIA driver required for -use_cuda 1)")
        else:
            try:
                smi = subprocess.run(
                    [nvidia],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                text = (smi.stdout or "") + (smi.stderr or "")
                # Parse "CUDA Version: XX.Y" from header
                import re

                m = re.search(r"CUDA Version:\s*([0-9]+)\.([0-9]+)", text)
                if m:
                    major = int(m.group(1))
                    if major < 12:
                        problems.append(
                            f"nvidia-smi reports CUDA Version {m.group(1)}.{m.group(2)}; "
                            "bundle ships CUDA 12 user libs (need driver CUDA >= 12)"
                        )
                elif smi.returncode != 0:
                    problems.append("nvidia-smi failed; GPU driver may be unavailable")
            except OSError as exc:
                problems.append(f"nvidia-smi failed: {exc}")

    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run fem_ENG_SCALE_C1_wingbox_1m_cuda_logview from this relocatable bundle. "
            "Reads parameters.json and launches bin/jlanczos_direct with bundled runtime libs."
        )
    )
    parser.add_argument(
        "params",
        nargs="?",
        default=str(BUNDLE_ROOT / "parameters.json"),
        help="parameters.json path or case directory (default: ./parameters.json)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output root (default: <bundle>/output)",
    )
    parser.add_argument(
        "--method",
        default=None,
        help="Run only one eps_types entry by name (e.g. krylovschur)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command that would run, then exit",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip OpenMPI/driver/ldd self-checks",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run self-checks and exit",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Load matrices with the bundled binary then exit (timeout ~120s)",
    )
    args = parser.parse_args(argv)

    # Parse params early for cuda requirement in preflight
    params_path_early = Path(args.params).expanduser().resolve()
    require_cuda = True
    if params_path_early.is_file() and params_path_early.name == "parameters.json":
        try:
            import json as _json

            raw = _json.loads(params_path_early.read_text(encoding="utf-8"))
            arglist = raw.get("args") or []
            if "-use_cuda" in arglist:
                i = arglist.index("-use_cuda")
                if i + 1 < len(arglist) and str(arglist[i + 1]) in ("0", "false", "False"):
                    require_cuda = False
        except Exception:
            pass

    if not args.skip_preflight or args.preflight_only:
        problems = run_preflight(require_cuda=require_cuda)
        if problems:
            print("PREFLIGHT FAILED:", file=sys.stderr)
            for p in problems:
                print(f"  - {p}", file=sys.stderr)
            return 3
        print("PREFLIGHT OK")
        if args.preflight_only:
            return 0

    sys.path.insert(0, str(PYTHON_DIR))
    import run_regression as rr  # noqa: E402

    params_path = Path(args.params).expanduser().resolve()
    if params_path.is_dir():
        case_dir = params_path
        if not (case_dir / "parameters.json").exists():
            print(f"error: no parameters.json under {case_dir}", file=sys.stderr)
            return 2
    else:
        if params_path.name != "parameters.json" and not params_path.exists():
            print(f"error: missing {params_path}", file=sys.stderr)
            return 2
        case_dir = params_path.parent if params_path.name == "parameters.json" else params_path.parent
        if params_path.name != "parameters.json":
            # allow passing a renamed json by temporarily using its parent as case_dir
            # but load_case_parameters always reads case_dir/parameters.json
            if params_path.exists() and params_path.name != "parameters.json":
                print(
                    "error: pass a directory containing parameters.json, "
                    "or the path .../parameters.json",
                    file=sys.stderr,
                )
                return 2

    if not (case_dir / "parameters.json").exists():
        print(f"error: missing {case_dir / 'parameters.json'}", file=sys.stderr)
        return 2

    params = rr.load_case_parameters(case_dir)
    output_root = Path(args.output_dir).expanduser().resolve() if args.output_dir else (case_dir / "output")
    output_root.mkdir(parents=True, exist_ok=True)

    # Bundle layout: build.dir "." -> case_dir/bin/jlanczos_direct
    build_dir = rr.resolve_build_dir(params.get("case_name", case_dir.name), case_dir, params, argparse.Namespace(build_root=None))
    binary = rr.executable_path(build_dir, params.get("executable", "jlanczos_direct"))
    if not binary.exists():
        print(f"error: missing executable {binary}", file=sys.stderr)
        return 127

    method_configs = rr.load_eps_type_configs(params)
    if args.method:
        method_configs = [c for c in method_configs if c[0] == args.method]
        if not method_configs:
            available = ", ".join(c[0] for c in rr.load_eps_type_configs(params)) or "(none)"
            print(f"error: unknown --method {args.method!r}; available: {available}", file=sys.stderr)
            return 2

    if not method_configs:
        # single-solver parameters.json without eps_types
        method_configs = [("default", params.get("eps_type", "krylovschur"), {})]

    env = _ensure_runtime_env(rr.default_env())
    env.update(params.get("env") or {})
    env = _ensure_runtime_env(env)

    prepared = []
    for run_name, eps_type, method_config in method_configs:
        method_out = output_root / run_name
        method_out.mkdir(parents=True, exist_ok=True)
        method_params = rr.prepare_method_params(
            params, run_name, eps_type, method_out, method_config
        )
        method_params["executable"] = params.get("executable", "jlanczos_direct")
        method_params["mpi_processes"] = params.get("mpi_processes", 1)
        method_params["mpi_args"] = params.get("mpi_args", [])
        prepared.append((run_name, eps_type, method_params))

    use_shared = rr.shared_st_factorization_enabled(params) and len(prepared) >= 2
    mpi_n = int(params.get("mpi_processes", 1) or 1)
    mpi_args = list(params.get("mpi_args") or [])

    if args.smoke:
        return run_smoke(env, params, binary, build_dir, rr)

    if use_shared:
        batch_args = rr.build_shared_st_batch_args(params, prepared)
        command = [str(binary)] + rr.normalize_command_args(batch_args)
        if "-log_view" not in command:
            command.append("-log_view")
        if mpi_n > 1:
            command = ["mpiexec", "-n", str(mpi_n)] + mpi_args + command
        if args.dry_run:
            print("MODE: shared_st_batch")
            print("LD_LIBRARY_PATH=" + env.get("LD_LIBRARY_PATH", ""))
            print("CMD:", " ".join(command))
            return 0
        rc, cmd, batch_log = rr.run_shared_st_batch_command(
            params.get("executable", "jlanczos_direct"),
            batch_args,
            build_dir,
            output_root,
            env,
            mpi_n,
            mpi_args,
        )
        completed = rr.split_shared_st_batch_log(batch_log, prepared, cmd)
        print(f"EXIT_CODE: {rc}")
        print(f"batch_log: {batch_log}")
        print(f"completed_runs: {sorted(completed)}")
        return 0 if rc == 0 else rc

    # Single method (or forced --method with one entry)
    run_name, eps_type, method_params = prepared[0]
    command_args = list(method_params["args"])
    command_args = rr.set_option(command_args, "-eps_type", eps_type)
    command = [str(binary)] + rr.normalize_command_args(command_args)
    if "-log_view" not in command:
        command.append("-log_view")
    if mpi_n > 1:
        command = ["mpiexec", "-n", str(mpi_n)] + mpi_args + command
    if args.dry_run:
        print("MODE: single")
        print("LD_LIBRARY_PATH=" + env.get("LD_LIBRARY_PATH", ""))
        print("CMD:", " ".join(command))
        return 0
    ok = rr.run_case_command(
        method_params.get("executable", "jlanczos_direct"),
        command_args,
        build_dir,
        Path(method_params["output_dir"]),
        env,
        mpi_n,
        mpi_args,
    )
    print(f"run_name={run_name} eps_type={eps_type} ok={ok}")
    print(f"output_dir={method_params['output_dir']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
