# Compatibility

Which Intel Agent Toolkit releases this release of AgentSysPerf runs on, and how well each
combination has been checked. AgentSysPerf keeps its own version numbers; this table
records which toolkit each release has been run against.

**Status values:**
- **Validated:** run on a cluster of that combination, with the node count, date and commit given. On that cluster the LLM path, the gateway policy, mesh enrolment and the CPU-pinning basis were recorded with each run, and the phase conclusions were checked.
- **Expected:** the same interfaces as a validated row, but not run.
- **Unsupported:** known not to work.

## AgentSysPerf 2.0

| Toolkit | Components | Status |
|---|---|---|
| Toolkit Manager v1.2.0 (`intel/toolkit-manager`), agent-toolkit `release-2.0.0`, inference-toolkit v1.1.0 | Kubernetes 1.34.3, agent-sandbox v0.5.0, LiteLLM v1.84.0, Istio 1.27.3 ambient, Envoy Gateway 1.7.1 | **Validated, single node**: 2026-11-25, 2.0.0rc3, and 2.0.0rc4 (no cluster DNS for the task pods, the non-root driver and dashboard). Checked:<ul><li>Terminal-Bench tasks in image mode through LiteLLM, scored;</li><li>a run-streams ladder;</li><li>the cache bypass and cache-hit detection;</li><li>the guardrail's HTTP 500;</li><li>for rc4, eight tasks scoring test for test as they did with cluster DNS, through a public resolver and through a proxy alone.</li></ul>The node policies are the toolkit's (`AGENTSYSPERF_NRI_OWNER=toolkit`) |
| Toolkit Manager v2.0.0 (`intel/toolkit-manager`, tagged 2026-12-10), agent-toolkit v2.0.1, inference-toolkit v1.2.0 | Kubernetes 1.35.4, agent-sandbox v1.0.12 with the Go sandbox router, LiteLLM v1.105.7, Istio 1.27.9 ambient, Envoy Gateway 1.10.0, Keycloak 26.8.2 | **Validated, single node**: 2026-12-11, 2.0.0rc5, and again 2026-12-21, 2.0.0rc8 (the same checks with the rc8 images and both rc8 charts, each ending as it did on rc5; the installed dashboard upgraded in place to chart 0.4.0), with AgentSysPerf installed by this repository's Helm chart as in `docs/TOOLKIT_ONBOARDING.md` §2a. Checked:<ul><li>Terminal-Bench tasks in image mode, with no agent and through LiteLLM with its guardrail, scored;</li><li>the measurement profiles and the results store on a PVC;</li><li>the dashboard's pages;</li><li>the driver chart without the toolkit contract;</li><li>commands of 5 s to 150 s through the Go router, none answered with HTTP 502;</li><li>a task container that exits during its boot, and a router token the router rejects.</li></ul>2.0.0rc4 and earlier send every command as one request, so on this router a command longer than 30 s fails with HTTP 502. Under Istio ambient the driver stays in the mesh and reaches the router on TCP 15008, which agent-toolkit v2.0.1's NetworkPolicy `sandbox-router-mesh` admits. AgentSysPerf reads the CRDs at v1beta1 and accepts the v1.x router's name and token Secret. The token is that of a ServiceAccount with no rights of its own (`agentsysperf-router-client`), minted without `--audience`, because agent-toolkit v2.0.1's router lists no `--authz-tokenreview-audiences` (`docs/TOOLKIT_ONBOARDING.md` §2a step 5). The Go router answers HTTP 502 to a request whose answer has not started within 30 s (its `--response-header-timeout`, set by that flag or by the same key in the router's config file, named by `--config` or `SANDBOX_ROUTER_CONFIG`; agent-toolkit v2.0.1 sets neither), and the task pod's runtime answers a command only when the command ends. So every command whose timeout is above `AGENTSYSPERF_EXEC_POLL_ABOVE_S` (default 20 s), the agent's and the verifier's, is started in the pod and waited on there, in requests that each wait at most 25 s. Where the router's `--response-header-timeout` is raised to 180 s, the same as its `--proxy-timeout`, set `AGENTSYSPERF_EXEC_POLL_ABOVE_S` to about 170 in `asp-cluster-env`. Commands whose timeout is at most 170 s then go back to one blocking request each. Longer ones, every Terminal-Bench 2 verifier command among them, keep the in-pod wait, because `--proxy-timeout` still ends any request at 180 s (`docs/TOOLKIT_ONBOARDING.md` §3). The dashboard's launcher behind a gateway login (`launch.jobs.gatewayLogin`, the 2.0.0rc7 dashboard chart) was checked there on 2026-12-17 with the 2.0.0rc5 images, as a release with no route: the page renders, a smoke experiment started from it ran as a Job, and under the ambient mesh only a pod admitted on TCP 15008 reaches the dashboard (`deploy/dashboard/README.md`) |
| Every other row, with 2.0.1 | as in that row | **Expected**: 2.0.1 changes no contract key and no chart template; it has not been run on a cluster |
| The classic agentic stack (1.3.x) | agent-sandbox v0.5.0, GenAI gateway | **Validated**: 2.0.0rc2, on a 3-node cluster |
| Any toolkit, GPU serving metrics | — | **Unsupported** on the public v1.2.0 line, which serves no GPU models |

Multinode placement (run-streams across several sandbox nodes) is **Expected** on the public toolkit until it has been run on a multi-node Toolkit Manager cluster.

No toolkit release installs AgentSysPerf itself. One that does gets its own row here once it ships and passes the joint checks.

## Support window

- The window covers Toolkit Manager releases that ship an agent-toolkit layer, from v1.2.0 on: the current release and the one before it.
- A release that only updates this table ships within about four weeks of each Toolkit Manager GA.
- Dropping a toolkit line is announced one minor release ahead.

## The contract

`asp-cluster-env` carries `AGENTSYSPERF_CONTRACT_VERSION`, `N` or `N.M` (absent means 1).
Only the major is compared, and this release reads major 1. `docs/TOOLKIT_ONBOARDING.md` §3
lists the keys, which of them are required, and what reads each.
- Within a major version, keys are only added.
- Renaming, removing or redefining a key takes a new major version, announced one minor release ahead.
- Where a change is announced: the first paragraph of each release's CHANGELOG entry says whether the contract changed and names any key added. A new major version, and the release that announces it, is also listed here. Version 1 is the only one so far.
- The `agentsysperf.intel.com/` label domain does not change.
