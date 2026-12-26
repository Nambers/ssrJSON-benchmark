from . import _ssrjson_benchmark as internal
from .benchmark import run_benchmark, parse_file_result
from .report import generate_report_markdown, generate_report_pdf

try:
    from importlib.metadata import distributions
    from pathlib import Path

    # A stale egg-info in the working directory would shadow the installed one.
    _site = [str(Path(__file__).parents[1])]
    __version__ = next(distributions(name="ssrjson-benchmark", path=_site)).version
except Exception:
    __version__ = "0.0.0"

__all__ = [
    "generate_report_markdown",
    "generate_report_pdf",
    "internal",
    "run_benchmark",
    "parse_file_result",
    "__version__",
]
