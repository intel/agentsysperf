# Contributing

AgentSysPerf lives at https://github.com/intel/agentsysperf. Bug reports, benchmark
adapters, measurement layers, analyzers, engines and documentation fixes are all welcome.
Please read this page before opening a pull request.

### License

AgentSysPerf is licensed under the terms in [LICENSE](LICENSE) (Apache-2.0). By
contributing to the project, you agree to the license and copyright terms therein and
release your contribution under these terms.

### Sign your work

Please use the sign-off line at the end of the patch. Your signature certifies that you
wrote the patch or otherwise have the right to pass it on as an open source patch. The
rules are pretty simple: if you can certify the below (from
[developercertificate.org](http://developercertificate.org/)):

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
660 York Street, Suite 102,
San Francisco, CA 94110 USA

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.

Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

Then you just add a line to every git commit message saying:

    Signed-off-by: Joe Smith <joe.smith@email.com>

Using your known identity (sorry, no anonymous contributions.)

If you set your `user.name` and `user.email` git configs, you can sign your
commit automatically with `git commit -s`. A pull request whose commits lack the
sign-off is not merged.

### How changes land

1. **Open an issue first** for anything larger than a fix, so the design can be agreed
   before the code exists. Measurement changes in particular need a reason recorded: two
   runs whose measurement configuration differs are not comparable, so a change to what a
   layer records, a default, or an analyzer threshold is a behaviour change and is treated
   as one in the changelog.
2. **Fork and branch** from `main`. Keep one topic per branch and one topic per commit;
   write the commit body as *why*, not *what*.
3. **Run the gates locally** before pushing. They are what CI runs
   (`.github/workflows/ci.yml`):

   ```bash
   pip install -e ".[dev,dashboard,analytics,sandbox,postgres,trace]"
   ruff check .                                              # bug-class rules only (pyproject)
   python -m pytest -q -m "not load_sensitive"               # the suite; tests sit beside the code
   python -m pytest -q scripts/
   bandit -c pyproject.toml -r src scripts examples deploy -ll
   python scripts/gen_cli_docs.py --check                    # docs/CLI.md matches the Typer app
   python scripts/release/doc_refcheck.py                    # every path a document names exists
   python scripts/release/leak_check.py --commits HEAD       # the same, in the tree and in commit messages
   python scripts/release/add_spdx_headers.py --check        # every code/config file has the header
   ```

   `helm lint deploy/chart deploy/dashboard/chart` and the chart tests
   (`src/agentsysperf/test_driver_chart.py`, `src/agentsysperf/launch/test_k8s_jobs.py`)
   run when `helm` is installed; they skip, with a stated reason, when it is not.
4. **Open the pull request** against `main` and describe what changes for a user: a new
   flag, a changed default, a new stored field, a new measurement layer. Every commit
   carries `Signed-off-by`; the suite must be green on both supported Python versions.
5. **Review.** A maintainer reviews for the integrity rules in the README (measured not
   assumed; abort rather than degrade; absence recorded as absence, never as zero; no
   fabricated counters) before anything else.

### Writing code here

- Tests sit beside the code they cover (`src/agentsysperf/**/test_*.py`); a change comes
  with the test that would have caught its absence. Never weaken or delete a test to get
  green; say why in the pull request if one has to go.
- A plugin is registered on an entry-point group in `pyproject.toml`; `agentsysperf list`
  must show it. `docs/PLUGIN_DEVELOPMENT.md` has the contracts, and the snippets there are
  executed by the suite, so keep them runnable.
- Every new `AGENTSYSPERF_*` variable goes into `docs/CONFIGURATION.md`; every new or
  changed command is reflected in `docs/CLI.md` by `python scripts/gen_cli_docs.py`.
- Nothing site-specific goes into the tree: no hostnames, addresses, home directories,
  credentials or measured results from one lab; `scripts/release/leak_check.py` refuses
  the common shapes. Placeholders in angle brackets (`<node>`, `/home/<user>`) are fine.
- Nor into a commit message, and no `Co-Authored-By` trailer. `--commits` reads a
  branch's own first-parent line after `scripts/release/history_baseline.txt`: the
  public release is a squashed export, so the history before that commit never ships
  and is not scanned. A merge's message is read; the commits it brings in are read on
  their own branch. CI reads the commits of every push and pull request this way.
- New source files carry the copyright and SPDX header used throughout (`Apache-2.0`):
  `python scripts/release/add_spdx_headers.py <file>` adds it.

### Reporting security issues

Not through a public issue. See [SECURITY.md](SECURITY.md).

### Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).
