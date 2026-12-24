PY ?= .venv/bin/python
.PHONY: setup data test up stream eval eval-real bench down

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -e ".[dev]"

data:
	$(PY) -m telemetry_rca.simulate

test:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .
	$(PY) -m pytest -q

up:
	docker compose --profile job build
	docker compose up -d --wait
	$(PY) -m telemetry_rca.store.cassandra_store

# Kafka -> Spark -> Cassandra, then compare every window with pandas
stream:
	mkdir -p results
	$(PY) -m telemetry_rca.ingest.producer
	docker compose run --rm spark
	$(PY) -m telemetry_rca.ingest.check

# Add AGENTS="loudest rule llm llm_tools" when a model server is running (see README)
AGENTS ?= loudest rule
eval:
	$(PY) -m telemetry_rca.eval.simulated --store cassandra --agents $(AGENTS)

eval-real:
	$(PY) -m telemetry_rca.eval.rcaeval --download
	$(PY) -m telemetry_rca.eval.rcaeval --agents $(AGENTS)

bench:
	$(PY) -m telemetry_rca.eval.store_bench --store cassandra

down:
	docker compose down -v
