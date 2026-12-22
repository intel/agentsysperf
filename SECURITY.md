# Security Policy
Intel is committed to rapidly addressing security vulnerabilities affecting our customers and providing clear guidance on the solution, impact, severity and mitigation.

## Reporting a Vulnerability
Please report any security vulnerabilities in this project [utilizing the guidelines here](https://www.intel.com/content/www/us/en/security-center/vulnerability-handling-guidelines.html).

## What a deployment has to secure itself

AgentSysPerf is a benchmarking tool for an administrator to run on machines and clusters
they trust. The supported product is the command-line tool, `agentsysperf`.

**Reference implementation only.** The AgentSysPerf dashboard is a
sample UI provided for demonstration and evaluation. It is not part of the supported
AgentSysPerf product, which is the command-line tool. It has no authentication of its own
and is not intended for production use. If you deploy it, you are responsible for securing
it, for example behind ingress-nginx basic-auth or your platform's gateway, and for
restricting network access. In particular:

- **No login, roles or session identity** in any of the three Streamlit apps. Access
  control is whatever is in front of them. The dashboard chart refuses to render an
  Ingress without basic-auth unless `ingress.allowAnonymous` is set, admits only the
  ingress controller's pods to the dashboard's port, and runs as a non-root user.
- **A run started from the dashboard records an address, not a person.** `requested_by`
  is the `X-Forwarded-For` header, which any client can set.
- **The launch pages start work.** With `launch.jobs.enabled`, the page creates Kubernetes
  Jobs under the dashboard's ServiceAccount, so anyone who reaches it can start a run.
  Both launchers are off by default and are refused without a login in front.
- **TLS is yours.** The chart adds no certificate.

**The services a run starts speak plain HTTP, without authentication, and by default
listen on every interface.** Keep them on a network only the benchmark's own components
reach:

| Service | Default port | What it does |
| --- | --- | --- |
| node observer (`agentsysperf role-load serve`) | 9105 | cgroup load samples, node facts and PMU counter control; no credentials. `OBSERVER_BIND` narrows the address |
| task-pod runtime (the sandbox runtime in an image-mode task pod) | 8888 | runs commands in the task pod. The driver reaches it through the sandbox router, which checks a bearer token; off the Agent Toolkit no NetworkPolicy of ours stops another pod from calling it directly (`docs/KUBERNETES.md` §11) |
| Prometheus exporter, server mode | 9101 | the run's metrics, for a scrape |
| replay proxy (`agentsysperf.replay.proxy`) | 4001 | in replay mode, recorded model answers; no credentials. In record mode it forwards with the real upstream key, and so refuses to bind anything but loopback |

**The native monitoring stack is for a lab host.** `monitoring/run-native.sh` starts
Grafana with anonymous Admin access and the login form off, and Prometheus beside it,
neither with TLS.
