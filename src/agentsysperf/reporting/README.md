# AgentSysPerf Reporting

Visualization and reporting infrastructure for AgentSysPerf benchmark results.

## Available Report Generators

### MarkdownReportGenerator (core)

`agentsysperf report <run_id> --format md` — vendor-neutral, no extra
dependencies.

### PowerPoint (vendor plugins)

The core ships no PowerPoint generator. The Intel-branded executive deck
(`XeonPowerPointGenerator`, entry point `xeon_pptx`) lives in the Intel
plugin: `pip install -e plugins/intel`, then
`agentsysperf report <run_id> --format pptx`. `report` picks any installed
`agentsysperf.report_generators` plugin whose `output_formats` contains the
requested format (`--generator NAME` chooses when several do). See
`plugins/intel/README.md`.

## Extending

To add a new report generator:

1. Implement the `ReportGenerator` Protocol from `agentsysperf.protocols`
2. Add the class to `src/agentsysperf/reporting/__init__.py`
3. Register via entry point in `pyproject.toml` (optional for external packages)

**Protocol:**

```python
@runtime_checkable
class ReportGenerator(Protocol):
    name: str
    output_formats: frozenset  # e.g., frozenset(["html", "pdf"])
    
    def generate_report(
        self,
        *,
        run_id: str,
        store: ResultStore,
        output_path: Path,
    ) -> Path:
        """Generate a report and return the output path."""
        ...
```

## Dependencies

- `python-pptx>=1.0.0` — PowerPoint generation
- `matplotlib>=3.5` — Chart rendering
- `seaborn>=0.11` — Enhanced styling
- `pandas>=1.3` — Data manipulation

All dependencies are declared in `pyproject.toml`.
