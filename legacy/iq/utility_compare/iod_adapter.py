"""Execute the user's pinned public IOD functions without running its notebook suite.

This adapter does not reimplement IOD. It extracts declarations from the original
notebook and calls its unmodified finite-atom interaction and LP membership APIs.
The original numeric d+2 initialization remains counted. Stage-0 candidate
screening is disabled, so membership is checked against the whole given catalog.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import urllib.request
from dataclasses import replace
from typing import Any, Sequence

import numpy as np

REPOSITORY = "https://github.com/Thomas12012002/IOD-Indistinguishability-Optimal-Non-linear-Discovery-Query"
PINNED_COMMIT = "f850a683eb636b85f6b73dd0f2601a1c5cd94756"
NOTEBOOK_NAME = "IOD_Indistinguishability_Optimal_Discovery_Query.ipynb"
NOTEBOOK_SHA256 = "66c24755f42e904bfa648b072ea3914a10131bfa910979b24d12d52c4dabeefc"
RAW_NOTEBOOK = REPOSITORY.replace("github.com", "raw.githubusercontent.com") + "/" + PINNED_COMMIT + "/" + NOTEBOOK_NAME
_CACHE: dict[str, dict[str, Any]] = {}


def _safe_constant_value(node: ast.AST) -> bool:
    """Accept declarative constants, never top-level experiment calls."""
    permitted = (ast.Constant, ast.Name, ast.List, ast.Tuple, ast.Dict, ast.Set,
                 ast.UnaryOp, ast.BinOp, ast.Compare, ast.BoolOp, ast.IfExp,
                 ast.Attribute, ast.Subscript, ast.Slice, ast.Load, ast.Store,
                 ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
                 ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp,
                 ast.comprehension, ast.keyword)
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            if not isinstance(child.func, ast.Name) or child.func.id not in {
                "tuple", "float", "range", "enumerate", "Path"
            }:
                return False
        elif not isinstance(child, permitted):
            return False
    return True


def _declarations(source: str) -> ast.Module:
    tree = ast.parse(source)
    allowed_modules = {"__future__", "os", "hashlib", "json", "math",
                       "multiprocessing", "shutil", "time", "warnings",
                       "zipfile", "dataclasses", "itertools", "pathlib",
                       "typing", "numpy", "pandas", "scipy.optimize", "inspect"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            if not all(alias.name in allowed_modules for alias in node.names):
                raise RuntimeError("Unexpected import in the pinned IOD notebook")
            body.append(node)
        elif isinstance(node, ast.ImportFrom):
            if node.module not in allowed_modules or node.level:
                raise RuntimeError("Unexpected import in the pinned IOD notebook")
            body.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            body.append(node)
        elif isinstance(node, ast.Assign):
            if all(isinstance(t, ast.Name) for t in node.targets):
                if not _safe_constant_value(node.value):
                    raise RuntimeError(f"Unexpected executable assignment at line {node.lineno}")
                body.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.value is not None and not _safe_constant_value(node.value):
                raise RuntimeError(f"Unexpected executable assignment at line {node.lineno}")
            body.append(node)
        # Omit notebook entry point, top-level loops and calls. Definitions and
        # static configuration remain in original order, including replacements.
    return ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))


def _notebook_path(repo_dir: str | Path | None, download: bool) -> Path:
    if repo_dir is not None:
        supplied = Path(repo_dir)
        path = supplied if supplied.suffix == ".ipynb" else supplied / NOTEBOOK_NAME
        if not path.is_file():
            raise FileNotFoundError(f"IOD notebook not found: {path}")
        return path
    bundled = Path(__file__).resolve().parents[1] / "upstream" / NOTEBOOK_NAME
    if bundled.is_file():
        return bundled
    cached = Path(tempfile.gettempdir()) / "utility_compare_iod" / PINNED_COMMIT / NOTEBOOK_NAME
    if cached.is_file():
        return cached
    if not download:
        raise FileNotFoundError("Provide repo_dir or allow downloading the pinned IOD notebook")
    cached.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(RAW_NOTEBOOK, headers={"User-Agent": "utility-compare/1.0"})
    with urllib.request.urlopen(req, timeout=90) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != NOTEBOOK_SHA256:
        raise RuntimeError("Downloaded IOD notebook does not match its pinned SHA256")
    cached.write_bytes(payload)
    return cached


def load_iod(repo_dir: str | Path | None = None, download: bool = True) -> dict[str, Any]:
    """Load original declarations only and return their namespace.

    The SHA check deliberately fails closed on a changed notebook. The user can
    inspect and update the pin explicitly rather than silently changing a baseline.
    """
    path = _notebook_path(repo_dir, download)
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != NOTEBOOK_SHA256:
        raise RuntimeError(f"IOD notebook SHA256 mismatch: expected {NOTEBOOK_SHA256}, got {digest}")
    if digest in _CACHE:
        return _CACHE[digest]
    notebook = json.loads(payload)
    sources = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    source = "\n\n".join(sources)
    name = "_utility_compare_original_iod_" + digest[:12]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module  # dataclass and multiprocessing introspection
    try:
        exec(compile(_declarations(source), str(path), "exec"), module.__dict__)
    except Exception:
        sys.modules.pop(name, None)
        raise
    required = ("TrueUtility", "make_config", "run_iod_interaction",
                "compute_relaxation_sets", "formal_alpha_spill")
    if not all(callable(module.__dict__.get(k)) for k in required):
        raise RuntimeError("Pinned notebook does not expose the required original IOD APIs")
    commit = PINNED_COMMIT
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path.parent,
                                capture_output=True, text=True, timeout=5, check=True)
        commit = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    module.__dict__["__iod_provenance__"] = {
        "repository": REPOSITORY, "pinned_commit": PINNED_COMMIT,
        "local_repository_commit": commit, "notebook_sha256": digest,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "notebook": NOTEBOOK_NAME,
        "execution": "AST declarations only; no notebook main or experiment suite",
        "membership_scope": "full provided catalog; optional Stage-0 screening disabled",
    }
    _CACHE[digest] = module.__dict__
    return module.__dict__


def _theta(oracle: Any, d: int, L: int) -> np.ndarray:
    values = getattr(oracle, "theta", None)
    if values is None and getattr(oracle, "truth", None) is not None:
        truth = oracle.truth
        values = truth["theta"] if isinstance(truth, dict) else truth.theta
    if values is None:
        raise ValueError("Original IOD's simulator requires oracle.theta for its documented numeric initialization")
    theta = np.asarray(values, dtype=np.float64).reshape(-1)
    if theta.shape != (d * L,) or not np.isfinite(theta).all() or theta.min() < -1e-12 or not np.isclose(theta.sum(), 1.0):
        raise ValueError("oracle.theta must be a normalized nonnegative vector in attribute-major power order")
    if np.any((theta.reshape(d, L) > 1e-12).sum(axis=1) != 1):
        raise ValueError("Faithful original IOD simulator requires exactly one positive power atom per attribute")
    return theta


def run_iod(X: np.ndarray, oracle: Any, budget: int, epsilon: float,
            powers: Sequence[float], seed: int, repo_dir: str | Path | None = None,
            *, pair_pool_size: int = 20, estimate_directions: int = 16,
            compute_core: bool = False) -> dict[str, Any]:
    """Run the actual original IOD interaction and finite LP membership.

    Access to hidden coefficients is confined to the original documented simulator:
    numeric d+2 initialization and noiseless pair feedback. No exact coefficients
    are supplied to its solver. A diagnostic point estimate is added post hoc by
    averaging feasible LP extrema; that estimate is not an original IOD output.
    """
    values = np.asarray(X, dtype=np.float64)
    if values.ndim != 2 or not len(values) or values.shape[1] < 2 or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("X must be a nonempty finite [0,1] matrix with at least two attributes")
    atoms = np.asarray(powers, dtype=np.float64)
    if atoms.ndim != 1 or not len(atoms) or not np.isfinite(atoms).all() or atoms.min() <= 0 or len(np.unique(atoms)) != len(atoms):
        raise ValueError("powers must be a unique nonempty positive finite dictionary")
    if int(budget) != budget or budget < 0 or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("budget must be a nonnegative integer and epsilon finite and nonnegative")
    d, L = values.shape[1], len(atoms)
    mandatory = d + 2
    ns = load_iod(repo_dir)
    base = {"method": "IOD_original", "provenance": ns["__iod_provenance__"],
            "budget_cap": int(budget), "mandatory_required": mandatory,
            "stage0_screen": "disabled_full_catalog_membership",
            "theta_estimate_native": False,
            "theta_estimate_method": "mean of feasible LP extrema; diagnostic adapter extension"}
    if budget < mandatory:
        return {**base, "status": "budget_incompatible", "questions_total": 0,
                "mandatory_questions": 0, "pairwise_questions": 0, "trace": [],
                "theta_estimate": None, "polytope": None, "selected": None,
                "membership_status": "not_run", "runtime_seconds": 0.0,
                "message": f"Original IOD requires {mandatory} initialization questions, exceeding budget {budget}"}
    theta = _theta(oracle, d, L)
    theta_matrix = theta.reshape(d, L)
    indices = np.argmax(theta_matrix, axis=1)
    truth = ns["TrueUtility"](weights=theta_matrix.sum(axis=1), powers=atoms[indices],
                              theta=theta.copy(), power_indices=indices,
                              selected_power_band=atoms.copy())
    config = replace(ns["make_config"](), utility_mode="paper", powers=tuple(atoms),
                     exponent_range_policy="elicited_band", workers=1,
                     pair_pool_size=int(pair_pool_size), run_scalability=False)
    config.validate()
    start = time.perf_counter()
    interaction = ns["run_iod_interaction"](values, truth, config,
                     adaptive_questions=int(budget) - mandatory, seed=int(seed))
    sets = ns["compute_relaxation_sets"](interaction, float(epsilon), workers=1,
                                        compute_core=bool(compute_core))
    membership_done = time.perf_counter()
    rng = np.random.default_rng(int(seed) + 7907)
    solutions = [interaction.polytope.feasible_point()]
    for _ in range(max(0, int(estimate_directions))):
        solutions.append(interaction.polytope.solve(rng.normal(size=d * L))[1])
    estimate = np.mean(solutions, axis=0)
    selected = np.zeros(len(values), dtype=bool)
    selected[np.asarray(sets.safe_outer, dtype=int)] = True
    core = np.zeros(len(values), dtype=bool)
    if compute_core:
        core[np.asarray(sets.robust_core, dtype=int)] = True
    A, b = interaction.polytope.arrays()
    elapsed = time.perf_counter() - start
    return {**base, "status": "ok", "selected": selected,
            "theta_estimate": estimate, "polytope": interaction.polytope,
            "A_ub": A, "b_ub": b, "core": core,
            "questions_total": interaction.mandatory_questions + interaction.pairwise_questions,
            "mandatory_questions": interaction.mandatory_questions,
            "pairwise_questions": interaction.pairwise_questions,
            "trace": interaction.trace, "runtime_seconds": elapsed,
            "interaction_seconds": interaction.interaction_seconds,
            "classification_seconds": sets.classification_seconds,
            "native_runtime_seconds": membership_done - start,
            "diagnostic_estimate_seconds": time.perf_counter() - membership_done,
            "unresolved_membership_count": int(sets.ambiguous_outer_count),
            "membership_status": "exact_up_to_numeric_tolerance" if not sets.ambiguous_outer_count else "conservative_unresolved",
            "initialization_note": "Original d+2 numeric swing/ratio protocol; configured power band declared to both systems"}
