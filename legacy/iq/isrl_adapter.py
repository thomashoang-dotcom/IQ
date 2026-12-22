"""Run the pinned ICDE 2025 EA/AA implementation with an answer-only interface.

Author DQN, geometry and AA candidate selection are imported from the original
checkout. The wrapper provides bounded execution, separate training and timing,
stable catalog IDs, structured outputs, and a truth-independent EA fallback.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
from itertools import combinations
from pathlib import Path
import random
import signal
import subprocess
import sys
from threading import RLock, current_thread, main_thread
from time import perf_counter
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial import QhullError


AUTHOR_URL = "https://github.com/WANGWC1996/2025ICDE-Interactive-Search-with-Reinforcement-Learning.git"
AUTHOR_COMMIT = "f0d85126d8e664a273ffb1b647891688cad7fe99"
AUTHOR_SOURCE_FILES = (
    "Code/lowRL.py", "Code/highRL.py", "Code/structure/point.py",
    "Code/structure/point_set.py", "Code/structure/hyperplane.py",
    "Code/structure/hyperplane_set.py", "Code/structure/constant.py",
    "Code/structure/others.py", "Code/structure/rtree.py",
)
_RNG_LOCK = RLock()


class _TimeCap(TimeoutError):
    pass


class _GeometryError(RuntimeError):
    pass


def _git(path, *args):
    return subprocess.run(
        ["git", "-C", str(path), *args], check=True, capture_output=True,
        text=True, timeout=180,
    ).stdout.strip()


def _verify_repo(repo):
    repo = Path(repo).resolve()
    head = _git(repo, "rev-parse", "HEAD")
    if head != AUTHOR_COMMIT:
        raise ValueError(f"ISRL checkout {repo} has {head}, expected {AUTHOR_COMMIT}")
    try:
        _git(repo, "diff", "--no-ext-diff", "--quiet", "HEAD", "--",
             *AUTHOR_SOURCE_FILES, "Code/input", "userStudy/input")
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Tracked ISRL sources or data in {repo} were modified") from exc
    return repo


def prepare_author_code(cache_dir, existing_repo=None):
    """Verify a local checkout or fetch the single pinned author revision."""
    if existing_repo is not None:
        return _verify_repo(existing_repo)
    repo = Path(cache_dir).resolve() / f"isrl-author-{AUTHOR_COMMIT[:12]}"
    if (repo / ".git").is_dir():
        try:
            return _verify_repo(repo)
        except subprocess.CalledProcessError:
            # An interrupted clone can leave an initialized repository with no HEAD.
            pass
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "fetch", "-q", "--depth", "1", AUTHOR_URL, AUTHOR_COMMIT)
    _git(repo, "checkout", "-q", "--detach", "FETCH_HEAD")
    return _verify_repo(repo)


def read_catalog(repo, filename):
    """Read an author catalog. IDs correspond to zero-based row positions."""
    repo = _verify_repo(repo)
    roots = (repo / "Code" / "input", repo / "userStudy" / "input")
    name = Path(filename)
    if name.name != str(name):
        raise ValueError("Provide an author catalog filename, without directories")
    for root in roots:
        path = root / name
        if path.is_file():
            with path.open() as handle:
                shape = tuple(map(int, handle.readline().split()))
                data = np.loadtxt(handle, dtype=np.float64, ndmin=2)
            if len(shape) != 2 or data.shape != shape:
                raise ValueError(f"Invalid catalog header in {path.name}: {shape}, {data.shape}")
            return data
    raise FileNotFoundError(f"No author catalog named {name}")


def _catalog(x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("ISRL needs at least two rows and two finite numeric attributes")
    if x.min() < 0 or x.max() > 1:
        raise ValueError("ISRL input must have benefit-oriented attributes scaled to [0, 1]")
    return x


def _digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _candidate_ids(x, ids):
    if ids is None:
        ids = np.arange(len(x), dtype=np.int64)
    else:
        ids = np.asarray(ids)
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or
                not len(ids) or ids.min() < 0 or ids.max() >= len(x)):
            raise ValueError("candidate_ids must contain valid integer row IDs")
        ids = np.unique(ids)
    # Equal tuples produce zero-normal question hyperplanes in the author code.
    distinct = np.sort(np.unique(x[ids], axis=0, return_index=True)[1])
    return np.ascontiguousarray(ids[distinct], dtype=np.int64)


@lru_cache(maxsize=2)
def _author_modules(repo):
    code = repo / "Code"
    sys.path.insert(0, str(code))
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        loaded = [importlib.import_module(name) for name in (
            "highRL", "lowRL", "structure.point", "structure.point_set",
            "structure.hyperplane", "structure.hyperplane_set",
        )]
    finally:
        sys.dont_write_bytecode = write_bytecode
        sys.path.remove(str(code))
    for module in loaded:
        if not Path(module.__file__).resolve().is_relative_to(code):
            raise ImportError(f"Author module {module.__name__} is shadowed by {module.__file__}")
    return tuple(loaded)


def _source_fingerprints(repo):
    return {path: hashlib.sha256((repo / path).read_bytes()).hexdigest()
            for path in AUTHOR_SOURCE_FILES}


@contextmanager
def _random_stream(seed, torch):
    # The released code relies on three process-global RNGs. Restore caller RNGs.
    with _RNG_LOCK, torch.random.fork_rng(devices=[]):
        python_state, numpy_state = random.getstate(), np.random.get_state()
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        torch.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


@contextmanager
def _deadline(seconds):
    if seconds is None:
        yield lambda: None
        return
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("A time cap must be positive and finite")
    stop = perf_counter() + seconds

    def check():
        if perf_counter() >= stop:
            raise _TimeCap("Timed execution reached its configured wall-clock cap")

    def interrupt(_number, _frame):
        raise _TimeCap("Timed execution reached its configured wall-clock cap")

    hard = (hasattr(signal, "setitimer") and current_thread() is main_thread()
            and signal.getitimer(signal.ITIMER_REAL)[0] == 0)
    if hard:
        previous = signal.signal(signal.SIGALRM, interrupt)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield check
    finally:
        if hard:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


@contextmanager
def _glpk_model(glp, matrix, scale):
    """Install one sparse matrix with homogeneous cuts and a final sum equality."""
    matrix = sparse.coo_matrix(matrix)
    problem = glp.glp_create_prob()
    try:
        rows, cols = matrix.shape
        glp.glp_add_rows(problem, rows)
        for row in range(1, rows):
            glp.glp_set_row_bnds(problem, row, glp.GLP_UP, 0.0, 0.0)
        glp.glp_set_row_bnds(problem, rows, glp.GLP_FX, scale, scale)
        glp.glp_add_cols(problem, cols)
        for col in range(1, cols + 1):
            glp.glp_set_col_bnds(problem, col, glp.GLP_LO, 0.0, 0.0)
        nonzero = matrix.nnz
        ia, ja, ar = glp.intArray(nonzero + 1), glp.intArray(nonzero + 1), glp.doubleArray(nonzero + 1)
        for k, (row, col, value) in enumerate(zip(matrix.row, matrix.col, matrix.data), start=1):
            ia[k], ja[k], ar[k] = int(row) + 1, int(col) + 1, float(value)
        glp.glp_load_matrix(problem, nonzero, ia, ja, ar)
        options = glp.glp_smcp()
        glp.glp_init_smcp(options)
        options.msg_lev = glp.GLP_MSG_OFF
        yield problem, options
    finally:
        glp.glp_delete_prob(problem)


def _solve_glpk(glp, problem, options):
    code = glp.glp_simplex(problem, options)
    status = glp.glp_get_status(problem)
    if status == glp.GLP_NOFEAS:
        raise _GeometryError("infeasible")
    if code != 0 or status != glp.GLP_OPT:
        raise _GeometryError(f"Sparse GLPK failed: return code {code}, status {status}")


def _sparse_aa_geometry(cuts, dim, glp, scale):
    """Solve the same AA inner sphere and box LPs with sparse GLPK matrices.

    The released implementation rebuilds a mostly zero matrix per coordinate.
    Here nonnegativity is expressed with column bounds for the box, and all
    coordinate objectives reuse its constraint matrix. The sphere keeps the
    same original diagonal radius cuts, normalizations, and scaled equality.
    """
    matrix = np.asarray(cuts, dtype=np.float64).reshape(-1, dim)
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0):
        raise _GeometryError("AA received a zero normal")
    simplex = np.ones((1, dim))
    sphere = sparse.vstack((
        sparse.hstack((-sparse.eye(dim), np.ones((dim, 1)))),
        sparse.hstack((sparse.csr_matrix(matrix / norms[:, None]),
                       np.ones((len(matrix), 1)))),
        np.append(simplex, 0).reshape(1, -1),
    ), format="coo")
    with _glpk_model(glp, sphere, scale) as (problem, options):
        glp.glp_set_obj_dir(problem, glp.GLP_MAX)
        glp.glp_set_obj_coef(problem, dim + 1, 1)
        _solve_glpk(glp, problem, options)
        center = np.array([glp.glp_get_col_prim(problem, k) / scale for k in range(1, dim + 1)])
        radius = glp.glp_get_obj_val(problem) / scale
    box = sparse.vstack((sparse.csr_matrix(matrix), simplex), format="coo")
    upper, lower = np.empty(dim), np.empty(dim)
    with _glpk_model(glp, box, scale) as (problem, options):
        for k in range(dim):
            glp.glp_set_obj_coef(problem, k + 1, 1)
            glp.glp_set_obj_dir(problem, glp.GLP_MAX)
            _solve_glpk(glp, problem, options)
            upper[k] = glp.glp_get_obj_val(problem) / scale
            glp.glp_set_obj_dir(problem, glp.GLP_MIN)
            _solve_glpk(glp, problem, options)
            lower[k] = glp.glp_get_obj_val(problem) / scale
            glp.glp_set_obj_coef(problem, k + 1, 0)
    return center, radius, upper, lower


@dataclass(frozen=True)
class ISRLPolicy:
    method: str
    epsilon: float
    action_space_size: int
    dimensions: int
    catalog_sha256: str
    aa_sparse_lp: bool
    candidate_ids: np.ndarray
    agent: object
    modules: tuple
    torch: object


class _Interaction:
    def __init__(self, policy, x, epsilon):
        self.policy = policy
        self.x = x
        self.epsilon = epsilon
        self.dim = x.shape[1]
        _, _, point, point_set, hyperplane, hyperplane_set = policy.modules
        self.Point = point.Point
        self.Hyperplane = hyperplane.Hyperplane
        self.points = point_set.PointSet(P=[
            self.Point(dim=self.dim, id=int(i), coord=x[i]) for i in policy.candidate_ids
        ])
        self.analytic_initial_state = policy.method == "AA" and self.dim > 25
        self.region = self._initial_region(hyperplane_set.HyperplaneSet)
        self.pivot = None
        self.state = None
        self.candidates = []
        self.terminal_id = None
        self.num_updates = 0
        self.halfspaces = []

    def _initial_region(self, geometry):
        if not self.analytic_initial_state:
            return geometry(self.dim)
        # Before the first answer the feasible set is exactly the unit simplex.
        # This computes its initial vertices and center without a 500D Qhull call.
        region = geometry()
        region.initialize_hyperplanes(self.dim)
        region.ext_pts = [self.Point(dim=self.dim, coord=coord)
                          for coord in np.eye(self.dim)]
        center = np.full(self.dim, 1 / self.dim)
        for attr in ("center", "in_center", "out_center"):
            setattr(region, attr, self.Point(dim=self.dim, coord=center))
        region.in_radius = 1 / self.dim
        region.lower_point = self.Point(self.dim)
        region.upper_point = self.Point(dim=self.dim, coord=np.ones(self.dim))
        return region

    def observe(self):
        if len(self.points.points) == 1:
            self.terminal_id = self.points.points[0].id
            return "single_distinct_candidate"
        if self.policy.method == "EA":
            self.candidates, self.state = self.region.get_state_low(
                self.points, self.dim, self.epsilon, self.dim, self.dim
            )
            if not self.candidates:
                raise _GeometryError("EA state has no candidate")
            if len(self.candidates) == 1:
                self.terminal_id = self.candidates[0].id
                return "native_exact"
            return None
        if self.analytic_initial_state and not self.num_updates:
            self.state = np.concatenate((
                self.region.in_center.coord, [self.region.in_radius],
                self.region.upper_point.coord, self.region.lower_point.coord,
            ))
        elif self.policy.aa_sparse_lp:
            geometry = self.policy.modules[5]
            center, radius, upper, lower = _sparse_aa_geometry(
                self.halfspaces, self.dim, geometry.glp, geometry.SCALE
            )
            self.region.in_center.coord = center
            self.region.in_radius = radius
            self.region.upper_point = self.Point(dim=self.dim, coord=upper)
            self.region.lower_point = self.Point(dim=self.dim, coord=lower)
            self.state = np.concatenate((center, [radius], upper, lower))
        else:
            self.state = self.region.get_state_high()
        if not np.isfinite(self.state).all():
            raise _GeometryError("AA returned a nonfinite geometric state")
        if self.num_updates and self.region.in_radius <= 1e-10:
            self._require_feasible()
        width = np.linalg.norm(self.region.upper_point.coord - self.region.lower_point.coord)
        if width <= 2 * np.sqrt(self.dim) * self.epsilon:
            return "native_box"
        return None

    def action(self):
        if self.policy.method == "AA":
            if self.pivot is None:
                self.pivot = self.points.find_top_k(self.region.sample_vector(), 1)[0]
            options = self.region.find_candidate_hyperplanes(
                self.points, self.policy.action_space_size, self.pivot, self.epsilon
            )
            if not options:
                return None, None
            options.extend([options[0]] * (self.policy.action_space_size - len(options)))
        else:
            options = self._ea_actions()
        state = np.concatenate((self.state, *(h.norm for h in options)))
        if not np.isfinite(state).all():
            raise _GeometryError(f"{self.policy.method} produced a nonfinite DQN input")
        chosen = self.policy.agent.chooseAction(state)
        return options[chosen], (state, chosen)

    def _ea_actions(self):
        possible = self.candidates
        size = self.policy.action_space_size
        if len(possible) * (len(possible) - 1) < 2 * size:
            pairs = list(combinations(possible, 2))
            while len(pairs) < size:
                pairs.append(tuple(random.sample(possible, 2)))
        else:
            pairs = []
            used = set()
            while len(pairs) < size:
                pair = tuple(random.sample(possible, 2))
                if pair not in used:
                    pairs.append(pair)
                    used.add(pair)
        return [self.Hyperplane(p1=left, p2=right) for left, right in pairs]

    def apply(self, pair, winner_id):
        if winner_id == pair.p1.id:
            winner, loser = pair.p1, pair.p2
        elif winner_id == pair.p2.id:
            winner, loser = pair.p2, pair.p1
        else:
            raise ValueError(f"Oracle selected {winner_id}, which was not shown")
        boundary = self.Hyperplane(p1=loser, p2=winner)
        self.halfspaces.append(boundary.norm)
        self.region.hyperplanes.append(boundary)
        self.num_updates += 1
        self.pivot = winner
        if self.policy.method == "EA":
            if self.region.set_ext_pts() is False:
                self._require_feasible()
                raise _GeometryError("EA could not enumerate the feasible vertices")

    def _require_feasible(self):
        opt = linprog(
            np.zeros(self.dim), A_ub=self.halfspaces, b_ub=np.zeros(self.num_updates),
            A_eq=np.ones((1, self.dim)), b_eq=[1.0], bounds=(0, None), method="highs",
        )
        if opt.status == 2:
            raise _GeometryError("infeasible")
        if not opt.success:
            raise _GeometryError(f"Could not verify constraint feasibility: {opt.message}")

    def recommendation(self):
        if self.policy.method == "AA" and self.region.upper_point is not None:
            weight = (self.region.upper_point.coord + self.region.lower_point.coord) / 2
            kind = "AA midpoint"
        else:
            weight = np.mean([point.coord for point in self.region.ext_pts], axis=0)
            kind = "EA vertex-mean fallback"
        scores = self.x @ weight
        winner_id = self.terminal_id
        if winner_id is None:
            ids = self.policy.candidate_ids
            winner_id = int(ids[np.argmax(scores[ids])])
        else:
            kind = "EA native terminal" if self.policy.method == "EA" else "single candidate"
        return winner_id, scores, kind


def _new_agent(method, dim, action_size, modules):
    high, low = modules[:2]
    options = {
        "gamma": 0.8, "epsilon": 0.9, "alpha": 0.003, "maxMemorySize": 5000,
        "batch_size": 64, "action_space_size": action_size, "is_gpu": False,
    }
    if method == "AA":
        return high.Agent(dim=dim, **options)
    return low.AgentLow(input_size=dim * (dim + 1 + dim * dim) + action_size * dim, **options)


def train_isrl(repo, method, catalog, *, epsilon, episodes, seed, action_space_size=5,
               episode_turn_cap=60, training_seconds_cap=None, candidate_ids=None,
               aa_sparse_lp=False):
    """Train the released DQN using the author's sampled linear users.

    Training and test share observable catalog facts. Seeds differ and the
    holdout answer oracle is unavailable here. A timed or turn-capped episode
    gets no terminal reward. Zero optimizer updates yields no policy.
    """
    method = method.upper()
    if method not in ("AA", "EA") or episodes < 1 or action_space_size < 1:
        raise ValueError("Choose AA or EA, at least one episode, and a positive action space")
    if not 0 < epsilon < 1 or (episode_turn_cap is not None and episode_turn_cap < 1):
        raise ValueError("Specify a regret threshold in (0, 1) and a positive episode cap")
    if aa_sparse_lp and method != "AA":
        raise ValueError("The sparse LP option applies only to AA")
    prep_start = perf_counter()
    repo = _verify_repo(repo)
    sources = _source_fingerprints(repo)
    modules = _author_modules(repo)
    torch = modules[0].torch
    x = _catalog(catalog)
    candidates = _candidate_ids(x, candidate_ids)
    if method == "EA" and x.shape[1] > 10:
        raise ValueError("EA is limited to the paper's low-dimensional reference (d <= 10)")
    info = {
        "method": method,
        "source_commit": AUTHOR_COMMIT,
        "source_sha256": sources,
        "catalog_sha256": _digest(x),
        "candidate_ids_sha256": _digest(candidates),
        "candidate_count": len(candidates),
        "episodes_requested": episodes,
        "episodes_completed": 0,
        "dqn_updates": 0,
        "training_questions": 0,
        "positive_terminal_rewards": 0,
        "training_seconds_cap": training_seconds_cap,
        "episode_turn_cap": episode_turn_cap,
        "training_seed": seed,
        "device": "cpu",
        "native_regret_threshold": epsilon,
        # The published EA training script fixes this at .05.
        "training_regret_threshold": 0.05 if method == "EA" else epsilon,
        "action_space_size": action_space_size,
        "analytic_initial_simplex": method == "AA" and x.shape[1] > 25,
        "aa_lp_backend": "sparse_glpk_adapter" if aa_sparse_lp else "released_glpk",
        "preprocess_seconds": perf_counter() - prep_start,
    }
    reasons = Counter()
    training_start = perf_counter()
    policy = None
    with _random_stream(seed, torch):
        try:
            with _deadline(training_seconds_cap) as check:
                agent = _new_agent(method, x.shape[1], action_space_size, modules)
                policy = ISRLPolicy(method, epsilon, action_space_size, x.shape[1],
                                    info["catalog_sha256"], aa_sparse_lp, candidates,
                                    agent, modules, torch)
                for _ in range(episodes):
                    check()
                    session = _Interaction(policy, x, info["training_regret_threshold"])
                    training_user = session.region.sample_vector()
                    path = []
                    while True:
                        check()
                        reason = session.observe()
                        if reason:
                            break
                        if episode_turn_cap is not None and len(path) >= episode_turn_cap:
                            reason = "episode_turn_cap"
                            break
                        pair, decision = session.action()
                        if pair is None:
                            reason = "candidate_exhausted"
                            break
                        path.append(decision)
                        info["training_questions"] += 1
                        left, right = training_user.dot_prod(pair.p1), training_user.dot_prod(pair.p2)
                        session.apply(pair, pair.p1.id if left > right else pair.p2.id)
                    reasons[reason] += 1
                    if path:
                        terminal_state = np.append(session.state,
                                                   np.zeros(action_space_size * x.shape[1]))
                        for step, (features, decision) in enumerate(path):
                            final = step == len(path) - 1
                            next_state = terminal_state if final else path[step + 1][0]
                            reward = 100 if final and reason != "episode_turn_cap" else 0
                            agent.storeTransition(features, decision, reward, next_state)
                            info["positive_terminal_rewards"] += int(reward > 0)
                        agent.learn()
                    info["episodes_completed"] += 1
        except _TimeCap:
            reasons["training_time_cap"] += 1
        except (QhullError, _GeometryError) as exc:
            reasons["numeric_or_geometry_failure"] += 1
            info["detail"] = str(exc).splitlines()[0]
    info["training_seconds"] = perf_counter() - training_start
    info["training_stop_counts"] = dict(reasons)
    if policy is not None:
        info["dqn_updates"] = policy.agent.learn_step_counter
    if not info["dqn_updates"]:
        info["status"] = "no_training_updates"
        return None, info
    partial = info["episodes_completed"] < episodes or reasons["episode_turn_cap"] > 0
    info["status"] = "trained_partial" if partial else "trained"
    policy.agent.EPSILON = 0
    policy.agent.Q_eval.eval()
    return policy, info


def run_isrl(policy, catalog, answer: Callable[[int, int], int], *, seed,
             total_turn_cap=15, online_seconds_cap=None, certificate_check=False,
             checkpoint_turns=None):
    """Run a frozen policy. The answer callback receives two valid row IDs.

    A 0-based row ID is returned at each completed checkpoint. A timeout or
    numerical error preserves the last available recommendation and its turn.
    """
    if policy is None:
        raise ValueError("An ISRL inference run requires at least one DQN training update")
    if total_turn_cap is not None and total_turn_cap < 0:
        raise ValueError("The turn cap must be nonnegative")
    prep_start = perf_counter()
    x = _catalog(catalog)
    if x.shape[1] != policy.dimensions or _digest(x) != policy.catalog_sha256:
        raise ValueError("Released ISRL policy must be evaluated on the same catalog it trained on")
    result = {
        "method": policy.method, "recommended_id": None, "questions": 0,
        "history": [], "checkpoints": [], "rank_scores": None, "online_seconds": None,
        "recommendation_turn": None, "recommendation_rule": None, "stop_reason": None,
        "native_exact_verified": None, "certificate_max_violation": None,
        "backend_semantics": (
            "author DQN and candidate selection with sparse GLPK LP adapter"
            if policy.aa_sparse_lp else "author DQN and geometry, capped answer-only wrapper"
        ),
        "preprocess_seconds": perf_counter() - prep_start,
    }
    start = perf_counter()
    answer_seconds = 0.0
    requested_checks = None if checkpoint_turns is None else set(checkpoint_turns)
    with _random_stream(seed, policy.torch), policy.torch.inference_mode():
        try:
            with _deadline(online_seconds_cap) as check:
                session = _Interaction(policy, x, policy.epsilon)
                while True:
                    check()
                    stop = session.observe()
                    turn = len(result["history"])
                    rid, scores, rule = session.recommendation()
                    result.update(recommended_id=rid, rank_scores=scores,
                                  recommendation_turn=turn, recommendation_rule=rule)
                    if requested_checks is None or turn in requested_checks or stop:
                        result["checkpoints"].append({
                            "charged_turns": turn, "recommended_id": rid,
                            "online_seconds": perf_counter() - start - answer_seconds,
                        })
                    if stop:
                        result["stop_reason"] = stop
                        break
                    if total_turn_cap is not None and turn >= total_turn_cap:
                        result["stop_reason"] = "turn_cap"
                        break
                    pair, _ = session.action()
                    if pair is None:
                        result["stop_reason"] = "candidate_exhausted"
                        break
                    left, right = int(pair.p1.id), int(pair.p2.id)
                    prompt = {"turn": turn + 1, "left_id": left, "right_id": right, "winner_id": None}
                    result["history"].append(prompt)
                    oracle_start = perf_counter()
                    try:
                        winner = answer(left, right)
                    finally:
                        answer_seconds += perf_counter() - oracle_start
                    if isinstance(winner, (bool, np.bool_)) or winner not in (left, right):
                        raise ValueError(f"Oracle must return either {left} or {right}")
                    prompt["winner_id"] = int(winner)
                    session.apply(pair, winner)
        except _TimeCap:
            result["stop_reason"] = "time_cap"
        except (QhullError, _GeometryError) as exc:
            detail = str(exc).splitlines()[0]
            result["stop_reason"] = "infeasible" if detail == "infeasible" else "numeric_or_geometry_failure"
            result["detail"] = detail
    result["questions"] = len(result["history"])
    result["online_seconds"] = max(0.0, perf_counter() - start - answer_seconds)
    result["answer_seconds"] = answer_seconds
    if certificate_check and result["stop_reason"] == "native_exact":
        verify_start = perf_counter()
        vertices = np.stack([vertex.coord for vertex in session.region.ext_pts])
        all_scores = x @ vertices.T
        chosen = all_scores[result["recommended_id"]]
        violation = float(np.max((1 - policy.epsilon) * all_scores - chosen))
        result["certificate_max_violation"] = violation
        result["native_exact_verified"] = violation <= 1e-7
        result["certificate_check_seconds"] = perf_counter() - verify_start
    return result
