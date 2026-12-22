# Diagrams

Architecture and flow diagrams of AgentSysPerf, each generated from the code it
describes. The **spec sidecar (`*.json`) is the source**; a render is output. Renders are
standalone HTML with inline SVG (open one in a browser, no server and no build), are
regenerable from the spec, and are not tracked (`.gitignore` ignores
`docs/diagrams/**/*.html`). The three `run-streams/` diagrams also ship as PNG exports
beside their specs, because they are the figures the Streams documentation refers to and
a PNG export is a rendering session, not a build step.

| Diagram | Spec | Tracked render | Subject |
| --- | --- | --- | --- |
| `agentsysperf_architecture` | `.architecture.json` | none | the whole suite: driver, plugins, engines, result store, dashboards |
| `agent_tool_call_loop` | `.workflow.json` | none | the tool-call loop, with policy enforcement and the evidence trail |
| `agent_tool_call_loop_sandbox` | `.workflow.json` | none | the tool-call loop, with the driver, router and sandbox lifecycle |
| `run-streams/architecture` | `architecture.json` | `architecture.png` | `run-streams` components: orchestrator, slot workers, the two stream backends, store |
| `run-streams/sequence` | `sequence.json` | `sequence.png` | one task item through admission, provisioning, execution and cleanup |
| `run-streams/lifecycle` | `lifecycle.json` | `lifecycle.png` | the task-item state machine |

The two tool-call-loop specs are `schema_version: 2`; the others are `schema_version: 1`.
The `run-streams/` specs carry no type suffix in their names. The PNG exports predate the
last spec edit (which removed source line numbers from two labels, so the specs do not go
stale with the code); where a PNG and its spec disagree, the spec is right.

## The two tool-call-loop diagrams are not duplicates

They look like the same diagram twice. They are two different cuts of the
same subject and neither supersedes the other:

| | `agent_tool_call_loop` | `agent_tool_call_loop_sandbox` |
| --- | --- | --- |
| title | AgentSysPerf Tool-Call Loop | ...: Driver, Router & Sandbox Execution |
| nodes / edges | 13 / 13 | 17 / 22 |
| lanes / phases | 6 / 4 | 5 / 3 |
| views | `happy-path`, `policy-and-blocked`, `evidence-trail` | `happy-path`, `gaps`, `sandbox-lifecycle` |

The first emphasises policy enforcement and the evidence trail; the second the sandbox
lifecycle and the gaps in it. Check both before assuming one is stale.

## Regenerating a render from its spec

The specs are the source; re-render with any tool that reads them, and re-export the
PNGs from the result. Edit and review the spec, not the HTML. A spec names code by file
(`cli.py`, `orchestrator.py`), never by line number, so that it does not rot with every
edit to the module it points at.
