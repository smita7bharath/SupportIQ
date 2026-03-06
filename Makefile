.PHONY: install build-index run eval benchmark lint test verify scan-secrets

install:
	pip install -r requirements.txt

build-index:
	python scripts/build_index.py

run:
	python scripts/run_server.py

eval:
	python -m src.supportiq.eval.run_eval

benchmark:
	python scripts/benchmark.py --n 50 --concurrency 5

lint:
	ruff check src scripts loadtest

test:
	pytest -q

scan-secrets:
	python scripts/scan_secrets.py

verify:
	python scripts/verify.py
