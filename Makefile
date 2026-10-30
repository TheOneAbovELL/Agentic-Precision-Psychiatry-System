# Thin wrapper: every target forwards to scripts/tasks.py (which also works on Windows without make).
PY ?= python

.PHONY: check lint typecheck test test-all docs docs-check workflow ui-guard js-test demo

check lint typecheck test test-all docs docs-check workflow ui-guard js-test demo:
	$(PY) scripts/tasks.py $@
