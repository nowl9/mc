"""pm-maker adversarial model council.

Stage 0 zero-token pre-flight (closed-oven seal guard, secret blocker, sha256 manifest, baseline
pytest), a deterministic referee for the five pre-registered gates, blind parallel reviews by two
model providers, strict JSON validation, re-execution of every reproduction in a read-only DuckDB
sandbox, conditional escalation to a third reviewer, and a READ report.

Entry points: ``python -m council --help`` and :func:`council.runner.run_council`.
"""

__version__ = "1.0.0"
