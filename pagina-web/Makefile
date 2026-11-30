VERSION ?= 1.2.0
PY := .venv/bin/python

.PHONY: install run test parity samples card container container-pi logs down clean

install:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r requirements-dev.txt

run:
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8012

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PY) -m pytest -q

parity:
	$(PY) tools/parity_check.py --model fp32 --limit 20 --threads 4
	$(PY) tools/parity_check.py --model int8 --limit 20 --threads 4
	$(PY) tools/parity_check.py --model int8_384 --limit 20 --threads 4

samples:
	$(PY) tools/build_samples.py

card:
	$(PY) tools/build_model_card.py

container:
	docker compose up -d --build

container-pi:
	docker compose -f compose.yaml -f compose.pi.yaml up -d --build

logs:
	docker compose logs -f --tail=50

down:
	docker compose down

clean:
	rm -rf .pytest_cache app/__pycache__ app/static/__pycache__ tests/__pycache__ tools/__pycache__ .ruff_cache
