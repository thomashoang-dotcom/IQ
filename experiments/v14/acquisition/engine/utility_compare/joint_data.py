"""Fresh catalogs and evaluator-only continuous utilities for joint learning.

The observable catalog contains values parsed independently from complete item
paragraphs. No power dictionary or precomputed power features exist here. Hidden
weights and continuously valued powers are generated only by make_joint_truth.
The synthetic text interface is controlled and lossless, not a claim of general
natural-language comprehension.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import time

import numpy as np

SCHEMA_VERSION = 1
METADATA_NAME = "joint_data.json"
NUMERIC_NAME = "X_numeric.npy"
TEXT_MATRIX_NAME = "X_text.npy"
PARAGRAPH_NAME = "catalog.jsonl"
OFFSET_NAME = "paragraph_offsets.npy"
SAMPLE_NAME = "sample_paragraphs.json"
FAMILIES = ("independent", "correlated_clusters", "anti_correlated", "mixture")
_FACT = re.compile(r"(?<!\w)attribute_(\d{5,})\s*=\s*"
                   r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
                   r"(?=$|[\s,;]|\.(?=\s|$))")


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def attribute_names(d):
    return [f"attribute_{i:05d}" for i in range(_integer(d, "d"))]


def parse_paragraph(paragraph, d):
    """Parse a complete normalized record, without reading any numeric matrix."""
    d = _integer(d, "d")
    if not isinstance(paragraph, str):
        raise ValueError("catalog paragraph must be text")
    facts = _FACT.findall(paragraph)
    if len(facts) != d:
        raise ValueError(f"paragraph must contain exactly {d} explicit attribute facts")
    indices = np.fromiter((int(i) for i, _ in facts), dtype=np.int64, count=d)
    if not np.array_equal(np.sort(indices), np.arange(d)):
        raise ValueError("paragraph has duplicate, missing or unknown attributes")
    values = np.fromiter((float(v) for _, v in facts), dtype=np.float64, count=d)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("paragraph values must be finite normalized measurements")
    result = np.empty(d, dtype=np.float64)
    result[indices] = values
    return result


def render_paragraph(index, row):
    index = _integer(index, "index", 0)
    values = np.asarray(row, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("row must be a nonempty finite normalized vector")
    facts = "; ".join(f"attribute_{j:05d}={float(value)!r}" for j, value in enumerate(values))
    return (f"Item T{index} has the measured profile {facts}. "
            "Each attribute uses a normalized benefit scale from 0 to 1, where higher is better. "
            "These are item facts; they do not state the user's utility parameters or preferences.")


def _generation_plan(n, d, seed, distribution):
    if distribution != "mixed" and distribution not in FAMILIES:
        raise ValueError("distribution must be mixed or one of " + ", ".join(FAMILIES))
    streams = np.random.SeedSequence([seed, 18317]).spawn(5)
    hyper, latent_rng, independent, noise, row_rng = map(np.random.default_rng, streams)
    family = str(hyper.choice(FAMILIES)) if distribution == "mixed" else distribution
    k = min(d, int(hyper.integers(2, 17)))
    alpha = np.exp(hyper.normal(.25, .6, size=d))
    beta = np.exp(hyper.normal(.25, .6, size=d))
    clusters = hyper.integers(0, k, size=d)
    flips = hyper.random(d) < float(hyper.uniform(.1, .45))
    noise_scale = np.exp(hyper.normal(-3., .55, size=d))
    latent_alpha, latent_beta = float(np.exp(hyper.normal())), float(np.exp(hyper.normal()))
    latent = latent_rng.beta(latent_alpha, latent_beta, size=(n, k))
    base = row_rng.random((n, 1))
    anti_sign = hyper.random(d) < .5
    anti_sign[0] = False
    mixture_probability = float(hyper.uniform(.2, .8))
    mixture_rows = row_rng.random(n) < mixture_probability
    plan = {"family": family, "alpha": alpha, "beta": beta, "clusters": clusters,
            "flips": flips, "noise_scale": noise_scale, "latent": latent, "base": base,
            "anti_sign": anti_sign, "mixture_rows": mixture_rows,
            "independent_rng": independent, "noise_rng": noise}
    metadata = {"selected_family": family, "requested_distribution": distribution,
                "cluster_count": k, "latent_alpha": latent_alpha, "latent_beta": latent_beta,
                "mixture_probability": mixture_probability,
                "noise_scale_min": float(noise_scale.min()), "noise_scale_max": float(noise_scale.max()),
                "generator_seed": seed, "stream_namespace": 18317}
    parameters = {name: plan[name] for name in ("alpha", "beta", "clusters", "flips", "noise_scale", "anti_sign")}
    return plan, metadata, parameters


def _blocks(plan, n, d, block_rows):
    family = plan["family"]
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        shape = (stop-start, d)
        if family in {"independent", "mixture"}:
            independent = plan["independent_rng"].beta(plan["alpha"], plan["beta"], size=shape)
        if family in {"correlated_clusters", "mixture"}:
            values = plan["latent"][start:stop, plan["clusters"]]
            correlated = np.where(plan["flips"][None, :], 1.-values, values)
            correlated = np.clip(correlated + plan["noise_rng"].standard_normal(shape)*plan["noise_scale"], 0., 1.)
        if family == "independent":
            block = independent
        elif family == "correlated_clusters":
            block = correlated
        elif family == "anti_correlated":
            base = np.broadcast_to(plan["base"][start:stop], shape)
            block = np.where(plan["anti_sign"][None, :], 1.-base, base)
            block = np.clip(block + plan["noise_rng"].standard_normal(shape)*plan["noise_scale"], 0., 1.)
        else:
            block = np.where(plan["mixture_rows"][start:stop, None], independent, correlated)
        yield start, np.asarray(block, dtype=np.float64)


def draw_joint_matrix(n, d, seed=42, distribution="mixed", block_rows=64):
    """Small in-memory version of the exact streaming data law for training."""
    n, d = _integer(n, "n", 2), _integer(d, "d")
    seed, block_rows = _integer(seed, "seed", 0), _integer(block_rows, "block_rows")
    plan, _, _ = _generation_plan(n, d, seed, distribution)
    result = np.empty((n, d), dtype=np.float64)
    for start, block in _blocks(plan, n, d, block_rows):
        result[start:start+len(block)] = block
    return result


def make_joint_truth(d, seed=1051, power_range=None):
    """Evaluator-only normalized weights and strictly positive continuous powers.

    The user has one global power interval, elicited as a charged question by
    the experimental protocol. Individual powers are continuously distributed
    inside that interval. A random user's declared interval is sampled before
    its powers; it is not computed from hidden sample extrema. There is no
    candidate dictionary, discretization or rounded power assignment.
    """
    d, seed = _integer(d, "d"), _integer(seed, "seed", 0)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9213]))
    concentration = float(np.exp(rng.normal(-.2, .65)))
    if power_range is None:
        lower = float(np.exp(rng.normal(-.8, .45)))
        upper = lower + float(np.exp(rng.normal(.1, .5)))
        range_source = "random_user_declared_global_interval"
    else:
        interval = np.asarray(power_range, dtype=np.float64)
        if interval.shape != (2,) or not np.isfinite(interval).all() or not 0 < interval[0] < interval[1]:
            raise ValueError("power_range must be finite [lower,upper] with 0 < lower < upper")
        lower, upper = map(float, interval)
        range_source = "configured_user_declared_global_interval"
    shape_a, shape_b = map(float, np.exp(rng.normal(.2, .5, size=2)))
    weights = rng.dirichlet(np.full(d, concentration))
    powers = lower + (upper-lower)*rng.beta(shape_a, shape_b, size=d)
    if not np.isfinite(weights).all() or not np.isfinite(powers).all() or np.any(powers <= 0):
        raise FloatingPointError("Synthetic utility draw exceeded floating point support; no clipping was applied")
    return {"weights": weights, "powers": powers, "power_range": [lower,upper], "seed": seed,
            "population": {"weight_concentration": concentration,
                           "power_beta_shape_a": shape_a, "power_beta_shape_b": shape_b,
                           "power_range_source":range_source},
            "utility_family": "sum_i weights_i * x_i ** powers_i",
            "power_support": "continuous inside one user-elicited global interval; no finite candidate set"}


def simulate_range_answer(truth):
    """The simulated user's charged global-range answer, with no per-item powers."""
    interval=np.asarray(truth["power_range"],dtype=np.float64)
    if interval.shape!=(2,) or not np.isfinite(interval).all() or not 0<interval[0]<interval[1]:
        raise ValueError("truth must contain a valid user-declared global power range")
    lower,upper=map(float,interval)
    return {"power_range":[lower,upper],"question_cost":1,
            "text":f"All of my attribute powers lie between {lower!r} and {upper!r}.",
            "interpretation":"declared user bounds, not hidden per-attribute powers or empirical extrema"}


def score_values(X, weights, powers, batch_rows=64):
    X = np.asarray(X)
    weights, powers = np.asarray(weights, dtype=np.float64), np.asarray(powers, dtype=np.float64)
    batch_rows = _integer(batch_rows, "batch_rows")
    if X.ndim != 2 or not len(X) or weights.shape != (X.shape[1],) or powers.shape != weights.shape:
        raise ValueError("X, weights and powers must have matching dimensions")
    if (not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1., atol=1e-10)
            or not np.isfinite(powers).all() or np.any(powers <= 0)):
        raise ValueError("weights must lie on the simplex and powers must be finite positive values")
    scores = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), batch_rows):
        block = np.asarray(X[start:start+batch_rows], dtype=np.float64)
        if not np.isfinite(block).all() or np.any((block < 0) | (block > 1)):
            raise ValueError("utility inputs must be finite normalized measurements")
        scores[start:start+len(block)] = np.power(block, powers) @ weights
    return scores


def preference_paragraph(truth, names, style="ordinal_curvature", max_attributes=3):
    """Evaluator constructs limited volunteered evidence, never exact values.

    This is initial user-supplied information with explicitly zero charged
    questions, not a hidden numerical side channel. Names in the returned
    schema are derived only from attributes actually mentioned in the text.
    Vague input supplies no ranking or curvature evidence.
    """
    names = list(names)
    weights, powers = np.asarray(truth["weights"]), np.asarray(truth["powers"])
    if weights.shape != (len(names),) or powers.shape != weights.shape or len(set(names)) != len(names):
        raise ValueError("preference schema must match the evaluator's utility")
    count = min(len(names), _integer(max_attributes, "max_attributes"))
    if style == "vague":
        return {"text": "I want a balanced choice, but I cannot yet give a definite importance order or describe how my preferences curve.",
                "schema": [], "evidence": [], "question_cost": 0,
                "protocol": "volunteered vague paragraph; no hard preference evidence"}
    if style not in {"ordinal", "ordinal_curvature"}:
        raise ValueError("preference style must be ordinal, ordinal_curvature or vague")
    indices = np.argsort(-weights, kind="stable")[:count]
    mentioned = [names[int(i)] for i in indices]
    sentences = ["I am comparing complete records. Importance means the utility gain from an attribute's normalized worst value to its best, with other attributes held fixed."]
    evidence = []
    for more, less in zip(mentioned[:-1], mentioned[1:]):
        quote = f"{more} is more important than {less}"
        sentences.append(quote + ".")
        evidence.append({"kind": "attribute_mass_order", "more": more, "less": less, "quote": quote})
    if style == "ordinal_curvature":
        for index in indices:
            name, power = names[int(index)], float(powers[int(index)])
            if abs(np.log(power)) < .05:
                continue
            direction = "diminishing" if power < 1. else "accelerating"
            quote = f"{name} has {direction} returns across its normalized scale"
            sentences.append(quote + ".")
            evidence.append({"kind": "curvature", "attribute": name, "direction": direction, "quote": quote})
    sentences.append("I am unsure about the remaining attributes and I am not supplying exact weights or powers.")
    return {"text": " ".join(sentences), "schema": mentioned, "evidence": evidence, "question_cost": 0,
            "protocol": "volunteered limited ordinal/curvature paragraph; no exact parameter values",
            "maximum_mentioned_attributes": count}


class JointCatalog:
    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve()
        self.metadata = json.loads((self.directory/METADATA_NAME).read_text(encoding="utf-8"))
        if self.metadata.get("schema_version") != SCHEMA_VERSION or self.metadata.get("complete") is not True:
            raise ValueError("joint catalog is incomplete or unsupported")
        self.n, self.d, self.seed = (int(self.metadata[key]) for key in ("n", "d", "seed"))
        self.X_numeric = np.load(self.directory/NUMERIC_NAME, mmap_mode="r", allow_pickle=False)
        self.X = np.load(self.directory/TEXT_MATRIX_NAME, mmap_mode="r", allow_pickle=False)
        self.offsets = np.load(self.directory/OFFSET_NAME, mmap_mode="r", allow_pickle=False)
        if (self.X_numeric.shape != (self.n,self.d) or self.X.shape != (self.n,self.d)
                or self.offsets.shape != (self.n,) or self.X.dtype != np.dtype(np.float64)
                or self.X_numeric.dtype != np.dtype(np.float64)):
            self.close(); raise ValueError("joint catalog dimensions/dtypes disagree with metadata")
        self._names = None

    @property
    def names(self):
        if self._names is None:
            self._names = attribute_names(self.d)
        return self._names

    @property
    def attribute_names(self):
        return self.names

    def row_values(self, index):
        index = _integer(index, "index", 0)
        if index >= self.n:raise IndexError("catalog row outside data")
        return np.array(self.X[index], copy=True)

    def scores(self, weights, powers, batch_rows=64):
        return score_values(self.X, weights, powers, batch_rows)

    def read_paragraph(self, index):
        index = _integer(index, "index", 0)
        if index >= self.n:raise IndexError("catalog row outside data")
        with (self.directory/PARAGRAPH_NAME).open("rb") as stream:
            stream.seek(int(self.offsets[index]));document=json.loads(stream.readline())
        if document.get("item_id") != f"T{index}" or not isinstance(document.get("paragraph"),str):
            raise ValueError("paragraph index or item identity changed")
        return document["paragraph"]

    def validate(self, batch_rows=64, check_paragraphs=False):
        numeric_hash, text_hash = hashlib.sha256(), hashlib.sha256()
        for start in range(0,self.n,_integer(batch_rows,"batch_rows")):
            a=np.asarray(self.X_numeric[start:start+batch_rows]);b=np.asarray(self.X[start:start+batch_rows])
            if not np.array_equal(a,b):raise ValueError("numeric and text reconstructed values differ")
            numeric_hash.update(a.tobytes(order="C"));text_hash.update(b.tobytes(order="C"))
        if numeric_hash.hexdigest()!=self.metadata["numeric_sha256"] or text_hash.hexdigest()!=self.metadata["text_extracted_sha256"]:
            raise ValueError("catalog numerical hash changed")
        if check_paragraphs:
            h=hashlib.sha256()
            with (self.directory/PARAGRAPH_NAME).open("rb") as stream:
                for line in stream:h.update(line)
            if h.hexdigest()!=self.metadata["catalog_sha256"]:raise ValueError("catalog paragraph hash changed")
        return {"exact_numeric_match":True,"numeric_cells_checked":self.n*self.d,"paragraphs_checked":bool(check_paragraphs)}

    def close(self):
        for name in ("X_numeric","X","offsets"):
            array=getattr(self,name,None);mapping=getattr(array,"_mmap",None)
            if mapping is not None and not mapping.closed:mapping.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def prepare_joint_case(directory, n, d, seed=42, distribution="mixed", block_rows=64):
    n,d=_integer(n,"n",2),_integer(d,"d")
    seed,block_rows=_integer(seed,"seed",0),_integer(block_rows,"block_rows")
    directory=Path(directory).expanduser().resolve();directory.mkdir(parents=True,exist_ok=True)
    config={"n":n,"d":d,"seed":seed,"distribution":distribution}
    metadata_path=directory/METADATA_NAME
    if metadata_path.exists():
        old=json.loads(metadata_path.read_text())
        if any(old.get(key)!=value for key,value in config.items()):
            raise ValueError("existing joint catalog belongs to another case")
    if (directory/"Phi_text.npy").exists():
        raise ValueError("legacy fixed-power features exist here; choose a fresh work directory")
    estimated_bytes=int(n*d*(16+50)+n*350)
    existing_bytes=sum((directory/name).stat().st_size for name in (NUMERIC_NAME,TEXT_MATRIX_NAME,PARAGRAPH_NAME,OFFSET_NAME) if (directory/name).exists())
    if shutil.disk_usage(directory).free+existing_bytes<estimated_bytes:
        raise OSError(f"Insufficient disk; allow approximately {estimated_bytes/1024**3:.2f} GiB for this full raw catalog")
    _write_json(metadata_path,{"schema_version":SCHEMA_VERSION,"complete":False,**config})
    wall_start=time.perf_counter();started=time.perf_counter()
    plan,generator_metadata,parameters=_generation_plan(n,d,seed,distribution)
    numeric=np.lib.format.open_memmap(directory/NUMERIC_NAME,mode="w+",dtype=np.float64,shape=(n,d))
    for start,block in _blocks(plan,n,d,block_rows):numeric[start:start+len(block)]=block
    numeric.flush()
    np.savez_compressed(directory/"dataset_generation_parameters.npz",**parameters)
    generation_seconds=time.perf_counter()-started
    del plan
    started=time.perf_counter();offsets=np.lib.format.open_memmap(directory/OFFSET_NAME,mode="w+",dtype=np.int64,shape=(n,))
    paragraph_hash=hashlib.sha256();samples=[]
    with (directory/PARAGRAPH_NAME).open("wb") as stream:
        for index in range(n):
            document={"item_id":f"T{index}","paragraph":render_paragraph(index,numeric[index])}
            offsets[index]=stream.tell()
            encoded=(json.dumps(document,separators=(",",":"))+"\n").encode()
            stream.write(encoded);paragraph_hash.update(encoded)
            if index<2:samples.append(document)
    offsets.flush();_write_json(directory/SAMPLE_NAME,samples)
    serialization_seconds=time.perf_counter()-started
    started=time.perf_counter();recovered=np.lib.format.open_memmap(directory/TEXT_MATRIX_NAME,mode="w+",dtype=np.float64,shape=(n,d))
    numeric_hash,text_hash=hashlib.sha256(),hashlib.sha256();rows=0
    with (directory/PARAGRAPH_NAME).open("rb") as stream:
        for index,line in enumerate(stream):
            if index>=n:raise ValueError("paragraph catalog contains extra items")
            document=json.loads(line)
            if document.get("item_id")!=f"T{index}":raise ValueError("paragraph item identity changed")
            row=parse_paragraph(document.get("paragraph"),d)
            if not np.array_equal(row,numeric[index]):raise ValueError("independent paragraph parsing changed a value")
            recovered[index]=row;numeric_hash.update(numeric[index].tobytes());text_hash.update(row.tobytes());rows+=1
    if rows!=n:raise ValueError("paragraph catalog is missing items")
    recovered.flush();extraction_seconds=time.perf_counter()-started
    metadata={"schema_version":SCHEMA_VERSION,"complete":True,**config,"dtype":"float64","block_rows":block_rows,
        "numeric_cells":n*d,"numeric_sha256":numeric_hash.hexdigest(),"text_extracted_sha256":text_hash.hexdigest(),
        "exact_numeric_match":True,"catalog_sha256":paragraph_hash.hexdigest(),"catalog_bytes":(directory/PARAGRAPH_NAME).stat().st_size,
        "numeric_generation_seconds":generation_seconds,"paragraph_serialization_seconds":serialization_seconds,
        "input_extraction_seconds":extraction_seconds,"input_seconds":extraction_seconds,
        "feature_build_seconds":0.,"preparation_wall_seconds":time.perf_counter()-wall_start,
        "estimated_work_bytes":estimated_bytes,"generator":generator_metadata,
        "utility_parameters_in_catalog":False,"fixed_power_dictionary":False,"power_features_precomputed":False,
        "representation":"full raw numerical matrix versus independently parsed full paragraphs",
        "included_system_preprocessing":["input_extraction_seconds"],
        "excluded_dataset_preparation":["numeric_generation_seconds","paragraph_serialization_seconds"],
        "files":{"numeric":NUMERIC_NAME,"parsed_numeric":TEXT_MATRIX_NAME,"paragraphs":PARAGRAPH_NAME,"offsets":OFFSET_NAME,"samples":SAMPLE_NAME}}
    _write_json(metadata_path,metadata)
    for array in (numeric,recovered,offsets):
        mapping=getattr(array,"_mmap",None)
        if mapping is not None:mapping.close()
    return JointCatalog(directory)
