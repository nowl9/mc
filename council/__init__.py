"""pm-maker adversarial model council (COUNCIL_SPEC).

Stage 0 deterministic pre-flight (closed-oven hold-out guard, secret and privilege scanner, SHA-256
manifest with git HEAD, baseline pytest) -> blind parallel reviews (Reviewer_Alpha via google.colab.ai
or ``agy -p``; Reviewer_Beta via ``codex exec``), each provider flock-serialized and each reply validated
against ``council/schema.json`` -> clean-room read-only DuckDB sandbox for every reproduction snippet ->
zero-API fast path or Anthropic escalation judge (claude-sonnet-4-6 routine, claude-opus-4-6 forced for
prestate-freeze and live-deploy) -> READ report.

Entry points: ``python -m council --help`` (or ``pm-council``) and :func:`council.runner.run_council`.
"""

__version__ = "2.0.0"


def cli() -> int:
    """``python -m council`` and ``pm-council``: :func:`council.envguard.guard_process` first (credentials out of
    this process's environment block, the process non-dumpable), then :func:`council.runner.main`."""
    from .envguard import guard_process

    guard_process()
    from .runner import main

    return main()
