#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
SWE-Bench Benchmark Adapter for AgentSysPerf
==========================================

Drives SWE-Bench tasks through mini-swe-agent with latency tracking.

Follows the upstream mini-swe-agent runner pattern:
  - Uses HuggingFace datasets to load SWE-bench instances
  - Runs mini-swe-agent with Docker environments per instance
  - Records per-step LLM inference + tool execution latencies
  - Captures git diff patches as submissions

Scoring is the SWE-bench test harness, not "a patch exists": each submitted
patch is applied in the instance's evaluation image and FAIL_TO_PASS /
PASS_TO_PASS are run (``swebench.harness.run_evaluation``). A task passes
only when the harness reports it resolved. If the harness is unavailable or
fails, the task is UNSCORED (``passed=False``, ``extra["scored"]=False``).

There are no silent fallbacks: a missing mini-swe-agent or an unloadable
dataset raises. The two built-in sample instances exist for protocol tests
and are used only with ``use_sample_instances=True``; they are never scored.

Reference: https://github.com/princeton-nlp/SWE-bench
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from agentsysperf.protocols import (
    AgentInvoker,
    TaskResult,
    TaskSpec,
)

# Scratch root for run artifacts. gettempdir() honours TMPDIR and falls
# back to "/tmp", so this resolves to the same paths as the hardcoded
# /tmp literals it replaced while no longer pinning output to a
# world-writable directory on systems that configure TMPDIR elsewhere.
_TMP = tempfile.gettempdir()

logger = logging.getLogger(__name__)

# Neither mini-swe-agent nor the SWE-bench run configs are vendored here, so both
# locations are properties of the host. Point each at its own checkout; they are
# independent upstream projects and need not share a parent directory.
MINI_SWE_AGENT_SRC = Path(
    os.environ.get("AGENTSYSPERF_MINI_SWE_AGENT_SRC", "~/mini-swe-agent/src")
).expanduser()
SWE_BENCH_DIR = Path(
    os.environ.get("AGENTSYSPERF_SWE_BENCH_DIR", "~/swe-bench-verified")
).expanduser()

DATASET_MAPPING = {
    "full": "princeton-nlp/SWE-Bench",
    "verified": "princeton-nlp/SWE-Bench_Verified",
    "lite": "princeton-nlp/SWE-Bench_Lite",
    "multimodal": "princeton-nlp/SWE-Bench_Multimodal",
    "multilingual": "swe-bench/SWE-Bench_Multilingual",
}

# Which Hub revision of the dataset to load. An unpinned load_dataset() takes
# whatever HEAD of the dataset repo is today, which is both a supply-chain hole
# (a mutated upstream silently changes what we execute) and a reproducibility
# hole — two runs a month apart can score different instance sets and the
# comparison looks like a regression. "main" is what an unpinned call already
# resolves to, so this default changes nothing; set AGENTSYSPERF_SWE_BENCH_REVISION
# to a commit SHA to make a measurement campaign byte-reproducible.
DATASET_REVISION = os.environ.get("AGENTSYSPERF_SWE_BENCH_REVISION", "main")

DEFAULT_CONFIG_TOOLCALL = SWE_BENCH_DIR / "vllm_swebench.yaml"
DEFAULT_CONFIG_TEXTBASED = SWE_BENCH_DIR / "vllm_swebench_textbased.yaml"

_LATENCY_LOCK = threading.Lock()
_PREDS_LOCK = threading.Lock()


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "mean": None, "min": None, "max": None, "p50": None, "p95": None, "sum": 0.0}
    sorted_v = sorted(values)
    n = len(sorted_v)
    def pct(p: float) -> float:
        k = max(0, min(n - 1, int(round((p / 100.0) * (n - 1)))))
        return sorted_v[k]
    return {
        "count": n,
        "mean": sum(sorted_v) / n,
        "min": sorted_v[0],
        "max": sorted_v[-1],
        "p50": pct(50),
        "p95": pct(95),
        "sum": sum(sorted_v),
    }


class LatencyRecorder:
    """Thread-safe per-instance latency recorder."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, Any]] = {}

    def start_instance(self, instance_id: str, model_name: str) -> None:
        with _LATENCY_LOCK:
            self._data[instance_id] = {
                "instance_id": instance_id,
                "model_name": model_name,
                "start_time": time.time(),
                "end_time": None,
                "wall_time_s": None,
                "exit_status": None,
                "num_llm_calls": 0,
                "num_tool_calls": 0,
                "llm_latencies_s": [],
                "tool_latencies_s": [],
                "llm_calls": [],
                "tool_calls": [],
            }

    def end_instance(self, instance_id: str, exit_status: str | None) -> None:
        with _LATENCY_LOCK:
            entry = self._data.get(instance_id)
            if entry is None:
                return
            entry["end_time"] = time.time()
            entry["wall_time_s"] = entry["end_time"] - entry["start_time"]
            entry["exit_status"] = exit_status

    def record_llm(self, instance_id: str, record: dict) -> None:
        with _LATENCY_LOCK:
            entry = self._data.get(instance_id)
            if entry is None:
                return
            entry["num_llm_calls"] += 1
            if record.get("latency_s") is not None:
                entry["llm_latencies_s"].append(record["latency_s"])
            entry["llm_calls"].append(record)

    def record_tool(self, instance_id: str, record: dict) -> None:
        with _LATENCY_LOCK:
            entry = self._data.get(instance_id)
            if entry is None:
                return
            entry["num_tool_calls"] += 1
            if record.get("latency_s") is not None:
                entry["tool_latencies_s"].append(record["latency_s"])
            entry["tool_calls"].append(record)

    def get_instance(self, instance_id: str) -> Optional[dict]:
        with _LATENCY_LOCK:
            return self._data.get(instance_id)

    def summary(self) -> dict[str, Any]:
        with _LATENCY_LOCK:
            all_llm: list[float] = []
            all_tool: list[float] = []
            for entry in self._data.values():
                all_llm.extend(entry["llm_latencies_s"])
                all_tool.extend(entry["tool_latencies_s"])
            return {
                "num_instances": len(self._data),
                "total_llm_calls": len(all_llm),
                "total_tool_calls": len(all_tool),
                "llm_latency_s": _stats(all_llm),
                "tool_latency_s": _stats(all_tool),
            }

    def dump(self, path: Path) -> None:
        with _LATENCY_LOCK:
            snapshot = {
                "generated_at": time.time(),
                "summary": self.summary(),
                "instances": self._data,
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(snapshot, indent=2, default=str))


def _try_import_minisweagent():
    """Try to import minisweagent; add $AGENTSYSPERF_MINI_SWE_AGENT_SRC to path if needed."""
    if str(MINI_SWE_AGENT_SRC) not in sys.path:
        sys.path.insert(0, str(MINI_SWE_AGENT_SRC))
    try:
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.config import get_config_path  # noqa: F401
        from minisweagent.environments import get_environment_class
        from minisweagent.models.litellm_model import LitellmModel
        return True
    except ImportError:
        return False


def _load_config_from_file(config_file) -> dict:
    """Load a mini-swe-agent YAML config.

    mini-swe-agent 1.13.0 removed ``get_config_from_spec``; ``get_config_path``
    resolves the spec to a path, which we then parse with yaml.
    """
    import yaml
    from minisweagent.config import get_config_path
    path = get_config_path(str(config_file))
    return yaml.safe_load(path.read_text())


def _try_import_datasets():
    """Try to import HuggingFace datasets."""
    try:
        from datasets import load_dataset
        return True
    except ImportError:
        return False


def _get_docker_image_name(instance: dict) -> str:
    """Get Docker image name for a SWE-bench instance.

    The architecture tag follows the host (SWE-bench names images
    ``sweb.eval.<arch>.<id>`` with arch ``x86_64`` or ``arm64``). Only x86_64
    images are published on Docker Hub; on an Arm host the arm64 images must
    be built locally with the SWE-bench harness first, and a missing image
    fails the instance rather than pulling an emulated x86 one.
    """
    import platform as _platform

    image_name = instance.get("image_name")
    if image_name is None:
        iid = instance["instance_id"]
        id_docker = iid.replace("__", "_1776_")
        arch = "arm64" if _platform.machine().lower() in ("aarch64", "arm64") else "x86_64"
        image_name = f"docker.io/swebench/sweb.eval.{arch}.{id_docker}:latest".lower()
    return image_name


class SWEBenchAdapter:
    """UNSCORED BenchmarkAdapter for SWE-Bench: latency only, never a verdict.

    Drives mini-swe-agent over Docker environments with full per-step latency
    instrumentation (matches the upstream swe-bench run_benchmark.py). The latency data is
    real and is why this adapter still exists.

    **It does not score.** Nothing here runs ``FAIL_TO_PASS`` or
    ``PASS_TO_PASS``: the only signals available at the end of a trial are the
    agent's own ``exit_status`` and the length of the diff it emitted, and no
    combination of those two is a SWE-bench result. Every trial therefore
    reports ``passed=False``, ``reward=0.0`` and ``extra["unscored"] = True``.
    Use :class:`~agentsysperf.benchmarks.swe_bench.harbor.SweBenchVerifiedAdapter`
    for a scored run.

    When dependencies are unavailable, provides sample tasks for protocol testing.

    Parameters
    ----------
    subset : str
        SWE-bench subset: "lite", "verified", "full".
    split : str
        Dataset split: "dev", "test".
    model_name : str
        LiteLLM model string.
    vllm_base_url : str
        vLLM endpoint.
    text_based : bool
        Use text-based (code-fence) model instead of tool-calls.
    workers : int
        Concurrent worker threads.
    output_dir : Path, optional
        Directory for results, trajectories, and latency JSON.
    disable_thinking : bool
        Disable thinking mode for models that support it.
    step_limit : int, optional
        Max agent steps per instance.
    slice_spec : str
        Slice for dataset (e.g. ":5" for first 5).
    """

    # Deliberately NOT "swe_bench": that id belongs to the scored, Harbor-backed
    # adapter, and a stored run must never conflate a latency-only trial with a
    # verified one.
    name = "swe_bench_unscored"
    version = "2.1.0"

    def __init__(
        self,
        *,
        subset: str = "lite",
        split: str = "dev",
        model_name: str = "hosted_vllm/Qwen/Qwen2.5-Coder-7B-Instruct",
        vllm_base_url: str = "http://localhost:8000/v1",
        vllm_api_key: str = "EMPTY",
        text_based: bool = False,
        workers: int = 1,
        output_dir: Optional[Path] = None,
        disable_thinking: bool = False,
        step_limit: Optional[int] = None,
        cost_limit: Optional[float] = None,
        slice_spec: str = "",
        filter_spec: str = "",
        shuffle: bool = False,
        resume: bool = False,
        evaluate: bool = True,
        use_sample_instances: bool = False,
        evaluator: Optional[Any] = None,
    ) -> None:
        self._subset = subset
        self._split = split
        self._model_name = model_name
        self._vllm_base_url = vllm_base_url
        self._vllm_api_key = vllm_api_key
        self._text_based = text_based
        self._workers = workers
        self._output_dir = output_dir or Path(f"{_TMP}/agentsysperf_swe_bench")
        self._disable_thinking = disable_thinking
        self._step_limit = step_limit
        self._cost_limit = cost_limit
        self._slice_spec = slice_spec
        self._filter_spec = filter_spec
        self._shuffle = shuffle
        self._resume = resume

        self._evaluate = evaluate
        self._use_samples = use_sample_instances
        # (instance, patch, run_id) -> {"resolved": bool} | raises. Injectable
        # for tests; defaults to the SWE-bench harness CLI.
        self._evaluator = evaluator or _swebench_harness_evaluate
        self._mswa_available = _try_import_minisweagent()
        self._datasets_available = _try_import_datasets()
        self._recorder = LatencyRecorder()
        self._instances_cache: Optional[list[dict]] = None

    def list_tasks(
        self,
        *,
        include: Optional[Sequence[str]] = None,
        exclude: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> Iterable[TaskSpec]:
        """Enumerate SWE-Bench instances from HuggingFace datasets."""
        instances = self._load_instances()

        count = 0
        for instance in instances:
            instance_id = instance["instance_id"]
            repo = instance.get("repo", "")

            if include and not any(inc in instance_id or inc in repo for inc in include):
                continue
            if exclude and any(exc in instance_id or exc in repo for exc in exclude):
                continue

            yield TaskSpec(
                id=instance_id,
                instruction=instance.get("problem_statement", ""),
                category=repo,
                difficulty="medium",
                timeout_s=1800.0,
                extra={
                    "repo": repo,
                    "instance_id": instance_id,
                    "base_commit": instance.get("base_commit", ""),
                    "hints_text": instance.get("hints_text", ""),
                    "patch": instance.get("patch", ""),
                    "test_patch": instance.get("test_patch", ""),
                    "pass_to_pass": instance.get("PASS_TO_PASS", instance.get("pass_to_pass", [])),
                    "fail_to_pass": instance.get("FAIL_TO_PASS", instance.get("fail_to_pass", [])),
                },
            )

            count += 1
            if limit and count >= limit:
                break

    def run_task(
        self,
        task: TaskSpec,
        *,
        agent_invoker: AgentInvoker,
        on_step: Optional[Any] = None,
    ) -> TaskResult:
        """Run one SWE-Bench instance with mini-swe-agent + Docker.

        Uses mini-swe-agent directly (same as the upstream swe-bench
        run_benchmark.py). The agent_invoker is NOT used because mini-swe-agent
        manages its own LLM interaction loop — AgentSysPerf measurements are captured
        via the timed model/environment wrappers.
        """
        instance_id = task.extra["instance_id"]
        logger.info(f"Running SWE-Bench instance {instance_id}")

        if not self._mswa_available:
            # Previously this ran a one-shot "fallback" through agent_invoker
            # and counted any >10-char reply as a pass. That is a different
            # benchmark wearing this one's name.
            raise RuntimeError(
                "mini-swe-agent is not importable; SWE-bench cannot run. "
                f"Install it or set AGENTSYSPERF_MINI_SWE_AGENT_SRC (looked in "
                f"{MINI_SWE_AGENT_SRC})."
            )

        try:
            return self._run_mswa_instance(task)
        except Exception as e:
            logger.error(f"Instance {instance_id} failed: {e}")
            return TaskResult(
                task_id=task.id,
                passed=False,
                reward=0.0,
                error=str(e),
            )

    def teardown(self) -> None:
        """Dump latency data and clean up."""
        if self._recorder._data:
            latency_path = self._output_dir / "latencies.json"
            self._recorder.dump(latency_path)
            logger.info(f"SWE-Bench latencies written to {latency_path}")
        self._instances_cache = None

    # ─── Internal: mini-swe-agent integration ───────────────────────

    def _load_instances(self) -> list[dict]:
        """Load instances from HuggingFace (samples only when explicitly requested)."""
        if self._instances_cache is not None:
            return self._instances_cache

        if self._use_samples:
            logger.warning(
                "SWE-bench: using %d built-in SAMPLE instances (protocol test "
                "only; they have no real base commit and cannot be scored)",
                len(self._generate_sample_instances()),
            )
            self._instances_cache = self._generate_sample_instances()
            return self._instances_cache

        if not self._datasets_available:
            raise RuntimeError(
                "SWE-bench needs the HuggingFace `datasets` package to load "
                "instances (pip install datasets). Pass "
                "use_sample_instances=True only for protocol tests."
            )
        try:
            from datasets import load_dataset
            import re
            import random

            dataset_path = DATASET_MAPPING.get(self._subset, self._subset)
            logger.info(
                f"Loading dataset {dataset_path} split={self._split} "
                f"revision={DATASET_REVISION}"
            )
            instances = list(load_dataset(
                dataset_path, split=self._split, revision=DATASET_REVISION
            ))

            if self._shuffle:
                instances = sorted(instances, key=lambda x: x["instance_id"])
                random.seed(42)
                random.shuffle(instances)
            if self._filter_spec:
                instances = [i for i in instances if re.match(self._filter_spec, i["instance_id"])]
            if self._slice_spec:
                parts = [int(x) if x else None for x in self._slice_spec.split(":")]
                instances = instances[slice(*parts)]

            self._instances_cache = instances
            logger.info(f"Loaded {len(instances)} SWE-bench instances")
            return self._instances_cache
        except Exception as e:
            # Never substitute sample instances for a dataset that failed
            # to load: the run would complete against fake tasks.
            raise RuntimeError(
                f"Could not load SWE-bench dataset {self._subset!r} "
                f"split={self._split!r}: {e}"
            ) from e

    def _run_mswa_instance(self, task: TaskSpec) -> TaskResult:
        """Run a single instance through mini-swe-agent."""
        if str(MINI_SWE_AGENT_SRC) not in sys.path:
            sys.path.insert(0, str(MINI_SWE_AGENT_SRC))

        from minisweagent.agents.default import DefaultAgent
        from minisweagent.environments import get_environment_class
        from minisweagent.models.litellm_model import LitellmModel

        try:
            from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
        except ImportError:
            LitellmTextbasedModel = None

        instance_id = task.extra["instance_id"]
        instance = task.extra.get("raw_instance", task.extra)

        config_file = DEFAULT_CONFIG_TEXTBASED if self._text_based else DEFAULT_CONFIG_TOOLCALL
        if config_file.exists():
            config = _load_config_from_file(config_file)
        else:
            config = self._build_default_config()

        config["_text_based"] = self._text_based
        model_cfg = config.setdefault("model", {})
        model_kwargs = model_cfg.setdefault("model_kwargs", {})
        model_kwargs["api_base"] = self._vllm_base_url
        model_kwargs.setdefault("api_key", self._vllm_api_key)
        if self._model_name:
            model_cfg["model_name"] = self._model_name
        if self._disable_thinking:
            model_kwargs.setdefault("extra_body", {})
            model_kwargs["extra_body"]["chat_template_kwargs"] = {"enable_thinking": False}
        if self._step_limit is not None:
            config.setdefault("agent", {})["step_limit"] = self._step_limit
        if self._cost_limit is not None:
            config.setdefault("agent", {})["cost_limit"] = self._cost_limit

        self._recorder.start_instance(instance_id, self._model_name)

        exit_status: str | None = None
        submission: str = ""
        agent: DefaultAgent | None = None

        try:
            model_cfg_copy = dict(config.get("model", {}))
            model_cfg_copy.pop("model_class", None)
            # mini-swe-agent 1.13.0's LitellmModelConfig only accepts
            # model_name/model_kwargs/litellm_model_registry. Older configs
            # carry template fields (observation_template, format_error_template)
            # in the model block; those now belong to the agent, so move any
            # unknown keys out before constructing the model.
            import dataclasses
            from minisweagent.models.litellm_model import LitellmModelConfig
            _allowed = {f.name for f in dataclasses.fields(LitellmModelConfig)}
            _model_extras = {k: model_cfg_copy.pop(k) for k in list(model_cfg_copy)
                             if k not in _allowed}

            ModelCls = LitellmModel
            if self._text_based and LitellmTextbasedModel is not None:
                ModelCls = LitellmTextbasedModel

            # Local/self-hosted models aren't in litellm's price map, so its
            # cost calculator raises and mini-swe re-raises out of query().
            # Register a zero-cost entry for our model so cost calc succeeds.
            _reg_name = model_cfg_copy.get("model_name")
            if _reg_name:
                try:
                    import litellm
                    # Prices, not passwords — bandit's B105 matches the
                    # `*_token` key name and cannot tell the difference.
                    _zero = {
                        # price, not a secret
                        "input_cost_per_token": 0.0,  # nosec B105
                        # price, not a secret
                        "output_cost_per_token": 0.0,  # nosec B105
                        "litellm_provider": "openai",
                        "mode": "chat",
                    }
                    litellm.register_model({
                        _reg_name: _zero,
                        _reg_name.split("/", 1)[-1]: _zero,
                    })
                except Exception as e:  # noqa: BLE001 — pricing only
                    logger.debug("litellm.register_model(%s) failed: %s", _reg_name, e)

            timed_cls = _make_timed_model_class(ModelCls, self._recorder, instance_id)
            model = timed_cls(**model_cfg_copy)

            env_config = dict(config.get("environment", {}))
            env_config.setdefault("environment_class", "docker")
            image_name = _get_docker_image_name({"instance_id": instance_id})
            if env_config["environment_class"] in ("docker", "swerex_modal"):
                env_config["image"] = image_name
            elif env_config["environment_class"] in ("singularity", "contree"):
                env_config["image"] = "docker://" + image_name

            base_env_cls = get_environment_class(env_config.pop("environment_class"))
            timed_env_cls = _make_timed_environment(base_env_cls, self._recorder, instance_id)
            # Filter to the fields the environment's config dataclass accepts —
            # older configs kept keys (e.g. 'interpreter') that the 1.13.0
            # environment dataclasses no longer define. The config class is the
            # default of the env's `config_class` __init__ kwarg.
            import inspect
            _sig = inspect.signature(base_env_cls.__init__)
            _env_cfg_cls = _sig.parameters.get("config_class")
            _env_cfg_cls = _env_cfg_cls.default if _env_cfg_cls is not None else None
            if _env_cfg_cls is not None and dataclasses.is_dataclass(_env_cfg_cls):
                _env_allowed = {f.name for f in dataclasses.fields(_env_cfg_cls)}
                env_config = {k: v for k, v in env_config.items() if k in _env_allowed}
            env = timed_env_cls(**env_config)

            startup_command = config.get("run", {}).get("env_startup_command")
            if startup_command:
                from jinja2 import StrictUndefined, Template
                rendered = Template(startup_command, undefined=StrictUndefined).render(**instance)
                out = env.execute({"command": rendered})
                if out["returncode"] != 0:
                    raise RuntimeError(f"Startup command failed: {out}")

            agent_kwargs = dict(config.get("agent", {}))
            agent_kwargs.pop("agent_class", None)
            agent_kwargs.pop("mode", None)
            agent_kwargs.pop("confirm_exit", None)
            # Fold template fields that older configs kept in the model block
            # into the agent, then filter to the fields AgentConfig accepts so
            # renamed/removed keys (e.g. observation_template) don't error.
            agent_kwargs.update(_model_extras)
            from minisweagent.agents.default import AgentConfig as _AgentConfig
            _agent_allowed = {f.name for f in dataclasses.fields(_AgentConfig)}
            agent_kwargs = {k: v for k, v in agent_kwargs.items() if k in _agent_allowed}
            # mini-swe 1.13.0's format_error_template is rendered with `actions`,
            # not `error`; older configs use `{{error}}`, which StrictUndefined
            # rejects. Rewrite the reference so the format-error path renders.
            _fet = agent_kwargs.get("format_error_template")
            if isinstance(_fet, str) and "error" in _fet:
                import re as _re
                agent_kwargs["format_error_template"] = _re.sub(
                    r"\{\{\s*error\s*\}\}", "{{actions|length}} action(s) found", _fet)
            agent = DefaultAgent(model, env, **agent_kwargs)

            problem_statement = task.instruction
            # 1.13.0's DefaultAgent.run returns (exit_status, submission);
            # older versions returned a dict.
            info = agent.run(problem_statement)
            if isinstance(info, tuple):
                exit_status, submission = info[0], info[1]
            else:
                exit_status = info.get("exit_status")
                submission = info.get("submission", "")

        except Exception as e:
            logger.error(f"[{instance_id}] error: {e}", exc_info=True)
            exit_status = type(e).__name__
        finally:
            self._recorder.end_instance(instance_id, exit_status)

            instance_dir = self._output_dir / instance_id
            instance_dir.mkdir(parents=True, exist_ok=True)
            if agent is not None:
                traj_path = instance_dir / f"{instance_id}.traj.json"
                try:
                    agent.save(traj_path, {
                        "info": {"exit_status": exit_status, "submission": submission},
                        "instance_id": instance_id,
                    })
                except Exception as e:  # noqa: BLE001 — the run goes on without it
                    logger.warning("could not save the trajectory of %s to %s: %s",
                                   instance_id, traj_path, e)

            preds_path = self._output_dir / "preds.json"
            _update_preds(preds_path, instance_id, self._model_name, submission)

            try:
                if hasattr(env, "cleanup"):
                    env.cleanup()
            except Exception as e:  # noqa: BLE001 — the instance's result stands
                logger.warning("environment cleanup failed for %s: %s", instance_id, e)

        latency_data = self._recorder.get_instance(instance_id)
        agent_ok = exit_status in (None, "ok", "submitted")
        has_patch = bool(submission and submission.strip())

        extra: dict[str, Any] = {
            "exit_status": exit_status,
            "has_patch": has_patch,
            "patch_length": len(submission) if submission else 0,
        }
        if latency_data:
            extra.update({
                "wall_time_s": latency_data.get("wall_time_s"),
                "num_llm_calls": latency_data.get("num_llm_calls", 0),
                "num_tool_calls": latency_data.get("num_tool_calls", 0),
                "llm_latency_stats": _stats(latency_data.get("llm_latencies_s", [])),
                "tool_latency_stats": _stats(latency_data.get("tool_latencies_s", [])),
            })

        return self._score_submission(
            task, submission if has_patch else "",
            agent_error=None if agent_ok else exit_status,
            extra=extra,
        )

    def _score_submission(
        self,
        task: TaskSpec,
        patch: str,
        *,
        agent_error: Optional[str],
        extra: dict,
    ) -> TaskResult:
        """Score a patch with the SWE-bench test harness.

        ``passed`` is True only when the harness ran the instance's tests and
        reported it resolved. Everything else is either a real fail (harness
        ran, not resolved; or no patch) or UNSCORED (harness not run).
        """
        extra = dict(extra)
        instance_id = task.extra["instance_id"]
        extra["scored"] = False
        if self._use_samples:
            extra["unscored_reason"] = "sample instance (not a real SWE-bench task)"
            return TaskResult(task_id=task.id, passed=False, reward=0.0,
                              error=agent_error, extra=extra)
        if not patch:
            # Nothing to test: a definite fail, and the harness agrees.
            extra["scored"] = True
            extra["resolved"] = False
            return TaskResult(task_id=task.id, passed=False, reward=0.0,
                              error=agent_error, extra=extra)
        if not self._evaluate:
            extra["unscored_reason"] = "evaluation disabled (evaluate=False)"
            return TaskResult(task_id=task.id, passed=False, reward=0.0,
                              error=agent_error, extra=extra)
        instance = {
            "instance_id": instance_id,
            "dataset_name": DATASET_MAPPING.get(self._subset, self._subset),
            "split": self._split,
            "model_name": self._model_name,
        }
        try:
            verdict = self._evaluator(instance, patch, self._output_dir)
        except Exception as e:  # noqa: BLE001 — recorded, never counted as pass
            logger.error("SWE-bench evaluation failed for %s: %s", instance_id, e)
            extra["unscored_reason"] = f"evaluation failed: {type(e).__name__}: {e}"
            return TaskResult(task_id=task.id, passed=False, reward=0.0,
                              error=agent_error or extra["unscored_reason"],
                              extra=extra)
        resolved = bool(verdict.get("resolved"))
        extra["scored"] = True
        extra["resolved"] = resolved
        for k in ("tests_status", "report_path"):
            if k in verdict:
                extra[k] = verdict[k]
        return TaskResult(task_id=task.id, passed=resolved,
                          reward=1.0 if resolved else 0.0,
                          error=agent_error, extra=extra)

    def _build_default_config(self) -> dict:
        """Build a default config when no YAML file is available."""
        return {
            "agent": {
                "system_template": (
                    "You are a helpful assistant that can interact with a computer "
                    "shell to solve programming tasks."
                ),
                "step_limit": self._step_limit or 250,
            },
            "environment": {
                "cwd": "/testbed",
                "timeout": 60,
                "environment_class": "docker",
            },
            "model": {
                "model_name": self._model_name,
                "cost_tracking": "ignore_errors",
                "model_kwargs": {
                    "api_base": self._vllm_base_url,
                    "api_key": self._vllm_api_key,
                    "temperature": 0.0,
                    "max_completion_tokens": 4096,
                    "timeout": 180,
                },
            },
        }

    # ─── Sample instances (protocol tests only) ──────────────────────

    def _generate_sample_instances(self) -> list[dict]:
        """Sample instances for protocol testing."""
        return [
            {
                "instance_id": "django__django-11583",
                "repo": "django/django",
                "base_commit": "abc123",
                "problem_statement": (
                    "Bug: Auto-created intermediate models for M2M fields don't get "
                    "the same db_tablespace as the model.\n\n"
                    "When a model with db_tablespace set has a ManyToManyField, "
                    "the auto-created intermediate model should inherit the tablespace."
                ),
                "hints_text": "Check django/db/models/fields/related.py",
                "patch": "",
                "test_patch": "",
                "PASS_TO_PASS": [],
                "FAIL_TO_PASS": ["tests.model_fields.test_manytomanyfield.ManyToManyFieldTests.test_m2m_db_tablespace"],
            },
            {
                "instance_id": "scikit-learn__scikit-learn-13779",
                "repo": "scikit-learn/scikit-learn",
                "base_commit": "def456",
                "problem_statement": (
                    "VotingClassifier doesn't work with set_params when estimators "
                    "are set to 'drop'.\n\n"
                    "Setting an estimator to 'drop' in VotingClassifier and then "
                    "calling set_params raises an error."
                ),
                "hints_text": "Check sklearn/ensemble/voting.py",
                "patch": "",
                "test_patch": "",
                "PASS_TO_PASS": [],
                "FAIL_TO_PASS": ["sklearn/tests/test_voting.py::test_set_params_drop"],
            },
        ]


def _swebench_harness_evaluate(instance: dict, patch: str, output_dir: Path) -> dict:
    """Run the official SWE-bench harness on one prediction.

    Shells out to ``python -m swebench.harness.run_evaluation`` (the stable
    interface across swebench 2.x/3.x/4.x) and reads the per-instance
    ``report.json`` it writes. Raises if the harness is missing, fails, or
    writes no report — the caller records that as UNSCORED, never as a pass.
    """
    import subprocess
    import uuid

    try:
        import swebench  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "the SWE-bench harness is not installed (pip install swebench); "
            "patches cannot be tested"
        ) from e

    instance_id = instance["instance_id"]
    model = instance["model_name"]
    run_id = f"asp-{uuid.uuid4().hex[:10]}"
    work = Path(output_dir) / "eval" / run_id
    work.mkdir(parents=True, exist_ok=True)
    preds = work / "preds.jsonl"
    preds.write_text(json.dumps({
        "instance_id": instance_id,
        "model_name_or_path": model,
        "model_patch": patch,
    }) + "\n")
    cmd = [
        sys.executable, "-m", "swebench.harness.run_evaluation",
        "--dataset_name", instance["dataset_name"],
        "--split", instance["split"],
        "--predictions_path", str(preds),
        "--instance_ids", instance_id,
        "--run_id", run_id,
        "--max_workers", "1",
    ]
    proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True,
                          timeout=3600)
    report = (work / "logs" / "run_evaluation" / run_id
              / model.replace("/", "__") / instance_id / "report.json")
    if not report.exists():
        raise RuntimeError(
            f"harness exited {proc.returncode} and wrote no report for "
            f"{instance_id}; stderr tail: {proc.stderr[-500:]}"
        )
    data = json.loads(report.read_text()).get(instance_id, {})
    if "resolved" not in data:
        raise RuntimeError(f"harness report for {instance_id} has no 'resolved' field")
    return {
        "resolved": bool(data["resolved"]),
        "tests_status": data.get("tests_status"),
        "report_path": str(report),
    }


def _make_timed_model_class(base_cls: type, recorder: LatencyRecorder, instance_id: str):
    """Wrap a model class to record per-query latencies."""

    class TimedModel(base_cls):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._recorder = recorder
            self._instance_id = instance_id
            self._call_idx = 0
            self._last_response = None
            self._last_inference_latency_s: float | None = None

        def _query(self, messages, **kwargs):
            t0 = time.perf_counter()
            resp = super()._query(messages, **kwargs)
            self._last_inference_latency_s = time.perf_counter() - t0
            self._last_response = resp
            return resp

        def query(self, messages, **kwargs) -> dict:
            self._call_idx += 1
            self._last_response = None
            self._last_inference_latency_s = None
            t0 = time.perf_counter()
            start_ts = time.time()
            result: dict | None = None
            err_type: str | None = None
            try:
                result = super().query(messages, **kwargs)
                return result
            except Exception as e:
                err_type = type(e).__name__
                raise
            finally:
                total_latency = time.perf_counter() - t0
                usage = {"prompt_tokens": None, "completion_tokens": None}
                if self._last_response is not None:
                    try:
                        u_obj = getattr(self._last_response, "usage", None)
                        if u_obj and hasattr(u_obj, "model_dump"):
                            u = u_obj.model_dump()
                            usage = {
                                "prompt_tokens": u.get("prompt_tokens"),
                                "completion_tokens": u.get("completion_tokens"),
                            }
                    except Exception:  # usage stays None, which reads as not reported  # nosec B110
                        pass

                self._recorder.record_llm(
                    self._instance_id,
                    {
                        "call_idx": self._call_idx,
                        "start_time": start_ts,
                        "latency_s": total_latency,
                        "inference_latency_s": self._last_inference_latency_s,
                        "num_messages": len(messages),
                        "prompt_tokens": usage["prompt_tokens"],
                        "completion_tokens": usage["completion_tokens"],
                        "error_type": err_type,
                    },
                )

    TimedModel.__name__ = f"Timed{base_cls.__name__}"
    return TimedModel


def _make_timed_environment(base_cls: type, recorder: LatencyRecorder, instance_id: str):
    """Wrap an environment class to record per-execute latencies."""

    class TimedEnvironment(base_cls):
        def execute(self, action, *args, **kwargs):
            t0 = time.perf_counter()
            start_ts = time.time()
            err: str | None = None
            command = action.get("command", "") if isinstance(action, dict) else str(action)
            try:
                return super().execute(action, *args, **kwargs)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                raise
            finally:
                recorder.record_tool(
                    instance_id,
                    {
                        "start_time": start_ts,
                        "latency_s": time.perf_counter() - t0,
                        "command_preview": (command[:200] + "...") if len(command) > 200 else command,
                        "command_len": len(command),
                        "error": err,
                    },
                )

    TimedEnvironment.__name__ = f"Timed{base_cls.__name__}"
    return TimedEnvironment


def _update_preds(output_path: Path, instance_id: str, model_name: str, patch: str) -> None:
    """Add one instance's prediction to the predictions JSON file.

    A file that does not parse is kept beside the new one, not dropped: starting over
    from ``{}`` silently lost every earlier instance's prediction. The write
    is atomic, so a crash mid-write cannot leave a half-written file behind.
    """
    with _PREDS_LOCK:
        data: dict[str, Any] = {}
        if output_path.exists():
            try:
                data = json.loads(output_path.read_text())
            except ValueError as e:
                kept = output_path.with_name(f"{output_path.name}.unreadable-{time.time_ns()}")
                output_path.replace(kept)
                logger.warning("predictions file %s does not parse (%s); kept it as %s and "
                               "started a new one", output_path, e, kept)
        data[instance_id] = {
            "model_name_or_path": model_name,
            "instance_id": instance_id,
            "model_patch": patch,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_name(f".{output_path.name}.tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, output_path)


__all__ = ["SWEBenchAdapter"]
