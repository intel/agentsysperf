# Flat Memory Mode sandbox capacity

How many agent sandboxes a CXL server holds when the sandboxes may use the
Flat Memory Mode node next to the DRAM node, and what their tool steps cost
there, against the same server with every sandbox on the DRAM node.

Each sandbox is a Cloud Hypervisor microVM with 8 GiB of memory and one
vCPU that runs an agent's tool calls. The run fills node 0 (DRAM) with
sandboxes, then, in the flat layout, fills node 1 (CXL behind a DRAM cache)
as well, and measures every tool step in every sandbox. A sandbox stays on
the node it was started on.

| layout | where the sandboxes' memory is |
|---|---|
| dramonly | node 0 only: the baseline |
| flat | node 0 full, the rest on node 1 |

| workload | what a sandbox runs |
|---|---|
| steps | pandas and ripgrep in a loop |
| agent9 | a Terminal-Bench-style agent with nine tools and a 2 GiB dataset |
| traj | seven recorded Terminal-Bench 2 sessions replayed with their recorded think time |

This directory is a wrapper. The experiment lives in the internal
[agentic-sandboxes](https://github.com/intel-sandbox/agentic-sandboxes)
repo: the host kernel, the hypervisor build, the guest images and the fleet
controller. `run.sh` pins that repo and drives its
`experiments/accel/engines.sh` once per layout; `analysis.py` writes the
cells in the scaling experiment's shape. The microVM density experiment in
`experiments/vm_density` is a different run: one socket's DRAM, replayed
sessions only, with and without the accelerators.

## What the server needs

- Flat Memory Mode set in the BIOS: node 0 is the DRAM left as plain
  memory, node 1 is the flat node and has no CPUs. `run.sh check` says
  which mode the boot is in. With CXL as a plain NUMA node the cells still
  run, but they measure sandboxes on bare CXL, not Flat Memory Mode.
- The mm_offload host kernel (`run.sh kernel` builds and installs it), even
  for cells without checkpoints: the per-cell setup loads its modules.
- A DSA device on node 0. The per-cell setup configures the work queues
  whatever the engine, and has only run on servers that have one.
- Kernel build tools, git, cmake, nasm, a Rust toolchain, python3, numactl,
  accel-config, docker or rootless podman, sudo, and read access to the
  agentic-sandboxes repo and the internal kernel repo it pins. Behind a
  proxy, export `http_proxy` and `https_proxy`.

## Running it

```bash
export AGENTSYSPERF_HOME=/path/with/room        # work goes to $AGENTSYSPERF_HOME/flat_capacity: about 20 GB of
                                                # sources, builds and images
R=experiments/flat_capacity/run.sh

$R fetch                 # agentic-sandboxes at the pinned commit
$R kernel                # build + install the host kernel, arm a one-time boot into it
sudo reboot              # then uname -r shows 7.4.0-rc2-mmoff-rc2+
CONTAINER=podman $R build        # hypervisor, offload daemon, guest kernel, the three images
$R check                 # read-only: the mode, what is missing, the cells and how long they take
$R run                   # 6 cells: 3 workloads x dramonly, flat; no checkpoints
$R report
```

`run.sh kernel` leaves the server's default kernel as the default: the
reboot after the next one returns to it, and `sudo grub2-reboot <entry>`
arms the mm_offload kernel again. On a shared server check `who` before a
reboot. Nothing of the per-cell setup (work queues, huge page pools, the
tmpfs stores) survives a reboot; the cells set it up again.

A finished cell is skipped, so an interrupted run continues with the same
command, and a result set can be gathered over several sessions:

```bash
WORKLOADS=steps $R run           # one workload: 2 cells, about 25 min
$R run                           # the other two workloads
REPS=3 $R run                    # adds reps 2 and 3 of every cell
```

| knob | default | meaning |
|---|---|---|
| `LAYOUTS` | `dramonly flat` | the memory layouts, run in this order |
| `WORKLOADS` | `steps agent9 traj` | |
| `ENGINES` | `none` | `none` takes no checkpoints. `cpu`, `dsa`, `iaa`, `dsaiaa` add a checkpoint after every tool step through the offload daemon on that engine; then capacity is counted with the daemon's memory per sandbox |
| `REPS` | 1 | 3 for a result to quote |
| `RUN` | `capacity` | name of the result set under `$FC_HOME/results` |
| `DUR`, `DUR_TRAJ` | 600, 900 | seconds per steps / agent9 cell and per traj cell |
| `VM_GIB`, `RESERVE0` | 8, 40 | guest memory; GiB of node 0 kept for the host |
| `FAST_OVERRIDE`, `CAP_OVERRIDE` | sized from memory | sandboxes on node 0 and on node 1, for a smoke run |
| `DISK_DIR` | `$AS_WORK/fleetdisks` | per-sandbox disks of the traj workload; on XFS or btrfs they are reflinks |
| `AS_SRC`, `AS_REV` | `$FC_HOME/agentic-sandboxes`, the pinned commit | `AS_SRC=~/agentic-sandboxes AS_REV=` uses a checkout you already have, as it is |
| `AS_WORK` | `$FC_HOME/work` | set it to an existing agentic-sandboxes work directory to reuse its builds |
| `DRY_RUN` | 0 | 1: the kernel, build and run stages print their commands |

Sandboxes per node are sized by `engines.sh`: on node 0
`(MemTotal - RESERVE0) / (VM_GIB + overhead)`, on node 1
`(MemTotal - 6) / (VM_GIB + overhead)`, where the overhead is the room in
the node's tmpfs store for a checkpointing daemon (2 GiB steps, 5 GiB
agent9, 1 GiB traj) and is reserved with `ENGINES=none` too. A server with
125 GiB on node 0 and 252 GiB on node 1 gets 8 + 24, 6 + 18 and 9 + 27.

A smoke run of two short cells:

```bash
WORKLOADS=steps FAST_OVERRIDE=2 CAP_OVERRIDE=2 DUR=60 WARMUP=0 RUN=smoke $R run report
```

`WARMUP` is the report's warm-up in seconds (below); a 60 s cell has no step after the default one.

## Output

Under `$FC_HOME/results/$RUN`: one directory per cell,
`eng_<workload>_<layout>_n<N>_<engine>_r<rep>`, with the fleet controller's
`result.json` (every tool step with its sandbox and node, memory samples,
checkpoints); `engines.out`, the controller's printed summary of every
cell; and `run.json`, one record per `run.sh run` with the host, kernel,
NUMA nodes, the agentic-sandboxes commit and the binaries' versions.

```bash
python3 experiments/flat_capacity/analysis.py $FC_HOME/results/capacity --print --plots
```

`analysis.py` writes `all_results.json`, one record per cell in the scaling
experiment's shape (`config` with `density`, `placement` = the layout and
`phase_mix` = the workload; `agents[]`, one per sandbox, with its node,
turn durations and throughput) plus a `vm` block (sandboxes per node, steps
per hour, latency per tool and per node, checkpoints, memory), and
`analysis_report.json`: per workload and engine each layout with its reps
pooled, flat against dramonly (capacity gain, steps per hour, per-tool p50
and p99 ratios and their geometric mean), the node-1 sandboxes of the flat
layout against its node-0 sandboxes, and the findings as sentences.
`--plots` adds `plots/capacity.png` and `plots/latency_ratio.png`.

Latency is the steady state: steps that start 60 s or more after a cell's
first step (`--warmup`). For traj the rows are the recorded sessions, whose
turns take milliseconds, so their p99 moves more between reps than the
tools' of the other two workloads.

agentic-sandboxes' own `analysis/engines_report.py` reads the same cells and
adds the checkpoint columns. At the pinned commit it prints one section per
layout; before commit c395a13 it pooled both layouts of a workload into one
row, so do not use an older checkout's report on a result set with both.

## Checked

- `analysis.py` against the 15 flat cells recorded on a Xeon 6 server in
  Flat Memory Mode (2026-11-24, agentic-sandboxes
  `reference/accel_gnr_sp1.md`): the per-tool p50 and p99 match that run's
  report.
- `run.sh fetch check run report` on the same server on 2026-12-14, and
  again on 2026-12-15 at the pinned commit, the smoke run above (2 + 2 sandboxes, 60 s cells, kernel
  7.4.0-rc2-mmoff-rc2fi, CXL as a plain NUMA node that day): both cells
  ran, a second `run` skipped them, and the report flagged the flat cell
  as bare CXL.
- Not run from here yet: the kernel and build stages (the server already
  had the builds), full-length cells, a server in Flat Memory Mode, and
  the checkpoint engines.
