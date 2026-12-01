PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff

.PHONY: test lint audit synthetic dev oos cross-check report reproduce

test:
	$(PYTEST)

lint:
	$(RUFF) check .

audit:
	$(PYTHON) scripts/01_build_and_audit_data.py

synthetic:
	$(PYTHON) scripts/02_run_synthetic_checks.py

dev:
	$(PYTHON) scripts/03_run_dev_research.py

oos:
	$(PYTHON) scripts/04_run_oos_holdout.py

cross-check:
	$(PYTHON) scripts/05_run_cross_dataset_check.py

report:
	$(PYTHON) scripts/06_generate_report.py

reproduce: audit synthetic dev oos cross-check report test lint
