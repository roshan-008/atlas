PYTHON ?= .venv/bin/python
PYTEST ?= $(PYTHON) -m pytest

.PHONY: test compile stage1 provider-smoke recent live-workflow demo replication validate dashboard

test:
	PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTEST) -q -p no:cacheprovider

compile:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m compileall -q src bench tests

stage1:
	PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m bench.stage1_publishable

provider-smoke:
	PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m bench.provider_smoke --max-results 5

recent:
	PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m atlas.cli recent "retrieval augmented generation" --days 365 --top-k 8 --per-provider 10 --out-dir bench/results/recent_papers

live-workflow:
	PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m atlas.cli workflow-run "retrieval augmented generation" --config configs/atlas.live_no_key.toml --data-dir bench/results/live_workflow --run-id atlas_live_no_key_make

demo:
	PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m bench.public_demo

replication:
	PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m atlas.cli replicate examples/replication/mini_transformer.md --observed examples/replication/mini_transformer_observed.json --out-dir bench/results/replication_demo

dashboard:
	PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m atlas.cli dashboard --data-dir bench/results/public_demo/workflow_data --output bench/results/public_demo/atlas-dashboard.html

validate: compile test stage1 demo replication
