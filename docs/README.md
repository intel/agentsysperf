# docs/

Guides, references, methodology and design records. Start with the top-level
[`README.md`](../README.md); everything here goes deeper on one of its sections.

## Guides (start here)

| Document | Purpose |
|----------|---------|
| [`GETTING_STARTED.md`](GETTING_STARTED.md) | Day 1 to Day 5: install, run, understand, optimize, then a cluster |
| [`ANALYZER_GUIDE.md`](ANALYZER_GUIDE.md) | The nine analyzers: use cases, verdicts, decision trees |
| [`PLUGIN_DEVELOPMENT.md`](PLUGIN_DEVELOPMENT.md) | How to write benchmarks, measurements, analyzers, profiles, agent invokers and engines; every snippet is executed by the test suite |
| [`STREAMS.md`](STREAMS.md) | `run-streams`: the task-sized concurrency ladder, its gates, its scripts and how to read one |
| [`KUBERNETES.md`](KUBERNETES.md) | The driver as a Kubernetes Job: chart, placement, stores, recipes, troubleshooting, known gaps |
| [`TOOLKIT_ONBOARDING.md`](TOOLKIT_ONBOARDING.md) | On an Intel Agent Toolkit cluster (Toolkit Manager v1.2.0 and later) or the classic agentic stack: the contract, the presets, the dashboard; hand-making the contract elsewhere |
| [`COMPATIBILITY.md`](COMPATIBILITY.md) | Which toolkit releases this release runs on, how each was checked, the support window and the contract's versioning |

## References

| Document | Purpose |
|----------|---------|
| [`CLI.md`](CLI.md) | Every command and flag, generated from the Typer app |
| [`CONFIGURATION.md`](CONFIGURATION.md) | Every `AGENTSYSPERF_*` variable, measurement profiles, the store DSN, the cluster file |
| [`ENGINES.md`](ENGINES.md) | Execution engines: `docker`, `k8s-sandbox`, `host`; selection rules; writing one |
| [`measurement_layers.md`](measurement_layers.md) | What each measurement layer records, and its scope |
| [`STORAGE_LAYER.md`](STORAGE_LAYER.md) | The result store: SQLite and PostgreSQL schema, migrations, reading it from another project |
| [`BREAKDOWN_ANALYSIS.md`](BREAKDOWN_ANALYSIS.md) | Inference, execution and orchestration attribution per task |
| [`benchmark/methodology.md`](benchmark/methodology.md) | Replay benchmark methodology: fixture recording, proxy canonicalization |

## Methodology and design records

| Document | Purpose |
|----------|---------|
| [`methodology/DESIGN.md`](methodology/DESIGN.md) | The original design rationale: integrity principles, metric taxonomy |
| [`methodology/hw_metrics_catalog.md`](methodology/hw_metrics_catalog.md) | Hardware metrics catalog: what each counter means |
| [`methodology/platform_capability_policy.md`](methodology/platform_capability_policy.md) | Platform detection and capability gating policy |
| [`MEASUREMENT_POSTURE_IN_POD.md`](MEASUREMENT_POSTURE_IN_POD.md) | Which measurement layers run when the driver is a pod, and which deliberately do not |
| [`DESIGN_0013_PROVISIONING_TELEMETRY.md`](DESIGN_0013_PROVISIONING_TELEMETRY.md) | The `environment_provisions` tables: recording provisioning instead of inferring it |
| [`adr/`](adr/) | Architecture Decision Records |
| [`contracts/`](contracts/) | The original protocol reference, routing strategies and study YAMLs, kept as historical reference |
| [`diagrams/`](diagrams/README.md) | Architecture and flow diagrams (specs plus the run-streams PNGs) |

## Elsewhere in the repository

| Document | Purpose |
|----------|---------|
| [`../examples/README.md`](../examples/README.md) | The driver scripts |
| [`../scripts/README.md`](../scripts/README.md) | Operational scripts, and the run-streams ladder scripts |
| [`../fixtures/README.md`](../fixtures/README.md) | Replay fixtures: what ships (a format placeholder), recording your own |
| [`../experiments/README.md`](../experiments/README.md) | The standalone density-contention experiment |
| [`../deploy/chart/README.md`](../deploy/chart/README.md), [`../deploy/dashboard/README.md`](../deploy/dashboard/README.md), [`../deploy/cluster/README.md`](../deploy/cluster/README.md) | The charts and the node topology |
| [`../monitoring/README.md`](../monitoring/README.md) | Prometheus, Pushgateway and Grafana for a host |
| [`../harness/README.md`](../harness/README.md) | The standalone shell harness that preceded the runtime |
