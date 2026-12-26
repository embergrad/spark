"""Read Spark run metadata without modifying the original event stream."""

import re
from datetime import datetime
from uuid import UUID


def text(value):
    return isinstance(value, str) and bool(value.strip())


def digest(value):
    return text(value) and re.fullmatch(r"[0-9a-fA-F]{64}", value)


def run_path(value):
    return (
        text(value)
        and "\\" not in value
        and value.count("/") <= 1
        and all(part and not part.startswith(".") for part in value.split("/"))
    )


def timestamp(value):
    if not text(value) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|\+00:00)", value):
        return False
    try:
        datetime.fromisoformat(value.removesuffix("Z"))
    except ValueError:
        return False
    return True


def legacy_header(key, run, events):
    config = run["config"].copy() if isinstance(run.get("config"), dict) else {}
    metrics = [e for e in events if e.get("kind") == "metric"]

    def field(*names):
        for source in (run, config):
            values = [source[k] for k in names if source.get(k) is not None]
            if values:
                return values[0] if all(v == values[0] for v in values) else None
        return None

    def common(name):
        values = [e[name] for e in metrics if e.get(name) is not None]
        return values[0] if values and all(v == values[0] for v in values) else None

    for name, alias in (("batch_size", "batch"), ("image_size", "size")):
        value = field(name, alias)
        if value is not None:
            config[name] = value
    ember, torch = field("ember"), field("torch")
    name = field("framework", "backend")
    if not name:
        name = ("ember" if ember else "pytorch") if bool(ember) != bool(torch) else common("backend")
    if name == "torch":
        name = "pytorch"
    version = field("version") or (ember if name == "ember" else torch if name == "pytorch" else None)
    backend = common("backend")
    if name and name == ("pytorch" if backend == "torch" else backend):
        version = version or common("version")
    env = config.get("environment")
    env = env if isinstance(env, dict) else {}
    revision = field("ember_revision")
    if not revision and isinstance(config.get("revision"), dict):
        revision = config["revision"].get("commit")
    repos = {"nico-byte/ember": {"commit": revision}} if revision else {}
    if field("spark_commit"):
        repos["nico-byte/spark"] = {"commit": field("spark_commit")}
    compiler = field("mojo", "sdk") or env.get("mojo")
    return {
        **run,
        "run_id": key,
        "config": config,
        "seed": field("seed"),
        "dataset": field("dataset"),
        "framework": {
            "name": name,
            "version": version,
            "mode": field("mode") or common("mode"),
            "compile_mode": field("compile_mode") or common("compile_mode"),
        },
        "compiler": {"name": "Mojo", "version": compiler, "verified": False} if compiler else None,
        "repos": repos,
        "hardware": {
            "device": field("device") or env.get("gpu"),
            "cuda_runtime": field("cuda"),
            "driver": field("driver") or env.get("driver"),
            "os": field("os") or env.get("platform"),
        },
    }


# The torch.compile mode behind each compiled variant the OI-20 benchmark names.
COMPILE_MODES = {"compile": "default", "reduce-overhead": "reduce-overhead", "max-autotune": "max-autotune"}


def training_header(run, events):
    """Restate an OI-20 training header in v2 terms, without vouching for more than it recorded.

    The benchmark logs the model settings in a `config` event after the header.
    Its headers with split counts but no manifest field also give the compiler as a
    bare package version and the PyTorch variant as one string, such as
    `reduce-overhead+cl+cudnn`. Anything else stays as written for validation.
    """
    run = run.copy()
    settings = next((e for e in events if e.get("kind") == "config"), None)
    if settings and isinstance(run.get("config"), dict):
        settings = {k: v for k, v in settings.items() if k not in ("kind", "timestamp", "backend", "mode")}
        run["config"] = {**settings, **run["config"]}
    dataset = run.get("dataset")
    if (
        not isinstance(dataset, dict)
        or dataset.get("name") != "oi20"
        or "split_counts" not in dataset
        or "manifest_sha256" in dataset
    ):
        return run
    run["dataset"] = {**dataset, "manifest_sha256": None}
    compiler = run.get("compiler")
    if isinstance(compiler, dict) and compiler.keys() == {"name", "version"}:
        # A package version does not identify the compiler binary.
        run["compiler"] = {
            "name": compiler["name"],
            "version": None,
            "package_version": compiler["version"],
            "version_output": None,
            "binary_sha256": None,
            "verified": False,
        }
    framework = run.get("framework")
    if isinstance(framework, dict) and framework.get("name") == "pytorch" and text(framework.get("mode")):
        base, plus, flags = framework["mode"].partition("+")
        if base in COMPILE_MODES:
            run["framework"] = {
                **framework,
                "mode": "compiled" + plus + flags,
                "backend": "inductor",
                "compile_mode": COMPILE_MODES[base],
            }
    return run


def attempt_id(key):
    suffix = re.search(
        r"[^/]-([0-9a-f]{32}|[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})\Z", key, re.IGNORECASE
    )
    return suffix and UUID(suffix[1]).version == 4


def header_errors(key, run):
    if run.get("run_id") != key or not run_path(key) or not attempt_id(key):
        yield "run_id must match the directory and end in -<uuid4>"
    if run.get("role") not in ("experiment", "baseline", "candidate", "control"):
        yield "Invalid role"
    if run.get("role") == "control":
        if not run_path(run.get("control_for")) or run["control_for"] == key:
            yield "Invalid control_for"
        if run.get("traced") is not False or not digest(run.get("source_sha256")):
            yield "Control requires traced: false and source_sha256"
    elif "control_for" in run:
        yield "Only controls may set control_for"
    if "resumed_from" in run and (
        not run_path(run["resumed_from"])
        or run["resumed_from"] == key
        or not {"epoch", "step"} <= run.keys()
    ):
        yield "Invalid resume identity or progress"
    for name in ("repos", "framework", "compiler", "hardware", "dataset", "seed", "config"):
        if name not in run:
            yield f"Missing {name}"
    if not isinstance(run.get("config"), dict):
        yield "Expected a config object"
    if run.get("seed") is not None and type(run["seed"]) is not int:
        yield "Expected integer seed or null"
    repos = run.get("repos")
    if not isinstance(repos, dict) or not repos:
        yield "Expected repository provenance"
    else:
        for name, repo in repos.items():
            if (
                not re.fullmatch(r"[^/\s]+/[^/\s]+", name)
                or not isinstance(repo, dict)
                or not {"commit", "dirty"} <= repo.keys()
                or repo["commit"] is not None
                and not (
                    text(repo["commit"])
                    and re.fullmatch(r"[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?", repo["commit"])
                )
                or repo["dirty"] is not None
                and type(repo["dirty"]) is not bool
            ):
                yield f"Invalid repository revision: {name}"
    framework = run.get("framework")
    if not isinstance(framework, dict) or not {"name", "mode", "version"} <= framework.keys():
        yield "Expected framework name, version and mode"
    else:
        name, mode = framework["name"], framework["mode"]
        if name == "pytorch" and text(mode):
            # Channels-last tensors and the cuDNN algorithm search are options of any mode.
            mode = mode.removesuffix("+cudnn").removesuffix("+cl")
        if not (
            (name == "ember" and mode in ("eager", "graph", "mojo-graph"))
            or (name == "pytorch" and mode in ("eager", "cuda-graph", "compiled"))
        ):
            yield "Invalid framework or mode"
        if framework["version"] is not None and not text(framework["version"]):
            yield "Invalid framework version"
        if mode == "compiled" and not (
            text(framework.get("backend")) and text(framework.get("compile_mode"))
        ):
            yield "Compiled PyTorch requires backend and compile_mode"
    compiler = run.get("compiler")
    if compiler is not None and (
        not isinstance(compiler, dict)
        or not {"name", "version", "version_output", "binary_sha256", "verified"} <= compiler.keys()
        or not text(compiler["name"])
        or type(compiler["verified"]) is not bool
        or compiler["binary_sha256"] is not None
        and not digest(compiler["binary_sha256"])
        or compiler["version_output"] is not None
        and not text(compiler["version_output"])
        or compiler["verified"]
        and not (text(compiler["version"]) and compiler["version_output"] and compiler["binary_sha256"])
        or not compiler["verified"]
        and compiler["version"] is not None
    ):
        yield "Invalid compiler binary evidence"
    hardware = run.get("hardware")
    if (
        not isinstance(hardware, dict)
        or "os" not in hardware
        or not isinstance(hardware.get("gpus"), list)
        or any(
            k not in hardware or hardware[k] is not None and not text(hardware[k])
            for k in ("driver", "cuda_runtime", "cuda_toolkit")
        )
    ):
        yield "Invalid hardware metadata"
    else:
        os = hardware["os"]
        if (
            os is not None
            and not text(os)
            and not (
                isinstance(os, dict)
                and text(os.get("name"))
                and text(os.get("kernel"))
                and type(os.get("wsl")) is bool
            )
        ):
            yield "Invalid operating system metadata"
        for gpu in hardware["gpus"]:
            if (
                not isinstance(gpu, dict)
                or not {"index", "uuid", "name", "vram_mib"} <= gpu.keys()
                or type(gpu["index"]) is not int
                or gpu["index"] < 0
                or any(gpu[k] is not None and not text(gpu[k]) for k in ("name", "uuid"))
                or gpu["vram_mib"] is not None
                and type(gpu["vram_mib"]) not in (int, float)
            ):
                yield "Invalid GPU metadata"
    dataset = run.get("dataset")
    if dataset is not None and (
        not isinstance(dataset, dict)
        or not text(dataset.get("name"))
        or "manifest_sha256" not in dataset
        or dataset["manifest_sha256"] is not None
        and not digest(dataset["manifest_sha256"])
        or not isinstance(dataset.get("split_counts"), dict)
        or any(type(n) is not int or n < 0 for n in dataset["split_counts"].values())
    ):
        yield "Invalid dataset metadata"


def v2_errors(key, events, skipped=0):
    if skipped:
        yield "Malformed metrics records"
    if (
        not events
        or events[0].get("kind") != "run"
        or type(events[0].get("schema")) is not int
        or events[0]["schema"] != 2
    ):
        yield "Expected a schema 2 run header first"
        return
    yield from header_errors(key, events[0])
    for i, event in enumerate(events):
        kind = event.get("kind")
        if not text(kind) or not timestamp(event.get("timestamp")):
            yield f"Event {i + 1} requires kind and UTC timestamp"
        if kind == "run" and i:
            yield "Multiple run headers"
        if any(k in event and (type(event[k]) is not int or event[k] < 0) for k in ("step", "epoch")):
            yield f"Invalid progress on event {i + 1}"
        if kind == "end":
            if i != len(events) - 1:
                yield "End must be the final event"
            if event.get("status") not in ("completed", "failed", "interrupted"):
                yield "Invalid or missing end status"
            if type(event.get("elapsed_s")) not in (float, int) or event["elapsed_s"] < 0:
                yield "Invalid or missing end elapsed_s"
        if kind == "metric":
            if "split" in event and event["split"] not in ("train", "val", "validation", "test"):
                yield "Invalid metric split"
            for field in ("accuracy", "map50", "lr", "loss", "elapsed_s", "samples_per_s"):
                value = event.get(field)
                if value is None:
                    continue
                if type(value) not in (int, float) or (
                    field in ("accuracy", "map50") and not 0 <= value <= 1
                ):
                    yield f"Invalid {field} on event {i + 1}"
        if kind == "point":
            if (
                not text(event.get("case"))
                or not text(event.get("phase"))
                or "step" not in event
                or (event["phase"] != "check" and "repetition" not in event)
            ):
                yield f"Invalid point identity on event {i + 1}"
            for field in (
                "call_ns",
                "elapsed_ns",
                "load_ns",
                "iterations",
                "pair",
                "position",
                "repetition",
            ):
                if field in event and (
                    type(event[field]) is not int
                    or event[field] > 2**63 - 1
                    or event[field] < (1 if field in ("call_ns", "elapsed_ns", "iterations") else 0)
                ):
                    yield f"Invalid {field} on event {i + 1}"
        if events[0].get("role") == "control":
            if event.get("traced", False) is not False or kind in ("kernel", "trace"):
                yield "Traced event in control"
            if isinstance(event.get("config"), dict) and event["config"].get("traced", False) is not False:
                yield "Conflicting trace configuration"


# Gaps in a header's evidence. They need a warning but leave the measurements readable.
PROVENANCE = {"Invalid compiler binary evidence", "Invalid dataset metadata"}


def read_run(key, data):
    events = data["events"]
    run = next((e for e in events if e.get("kind") == "run"), {})
    schema = run.get("schema", 1)
    if type(schema) is not int or schema not in (1, 2):
        return {"unsupported": True, "issues": [f"Unsupported schema: {schema}"]}
    if schema == 1:
        return {"header": legacy_header(key, run, events)}
    header = training_header(run, events)
    checked = [header if e is run else e for e in events]
    issues = list(dict.fromkeys(v2_errors(key, checked, data["skipped"])))
    return {"header": header, "issues": issues, "readable": PROVENANCE.issuperset(issues)}
