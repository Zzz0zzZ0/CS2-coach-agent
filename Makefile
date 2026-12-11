PYTHON_BOOTSTRAP ?= python3.11
PYTHON ?= .venv/bin/python
COMPOSE ?= docker compose
API_PORT ?= 8001
CELERY_POOL ?= solo
CELERY_CONCURRENCY ?= 1

INFRA_SERVICES = redis etcd minio standalone
CELERY = $(PYTHON) -m celery -A app.core.celery_app worker --loglevel=info --pool=$(CELERY_POOL) --concurrency=$(CELERY_CONCURRENCY)
UVICORN = $(PYTHON) -m uvicorn app.main:app --host 127.0.0.1 --port $(API_PORT)

.PHONY: bootstrap infra status seed graph-build silver-dataset eval-rag eval-tactics eval-players eval-v1 eval-holdout eval-negatives eval-fair frontend-install frontend frontend-build api worker dev analyze fetch-demos test clean

bootstrap:
	@command -v $(PYTHON_BOOTSTRAP) >/dev/null || (echo "Missing $(PYTHON_BOOTSTRAP); override PYTHON_BOOTSTRAP=/path/to/python3.11" && exit 1)
	@test -x $(PYTHON) || $(PYTHON_BOOTSTRAP) -m venv .venv
	@$(PYTHON) -m pip install --upgrade pip
	@$(PYTHON) -m pip install -r requirements-dev.txt -c requirements-lock.txt
	@test -f .env || (cp .env.example .env && echo "Created .env; fill in DASHSCOPE_API_KEY before using LLM features.")
	@$(MAKE) infra

infra:
	@$(COMPOSE) up -d $(INFRA_SERVICES)

status:
	@$(COMPOSE) ps

seed:
	@$(PYTHON) scripts/seed_knowledge.py

graph-build:
	@PYTHONPATH=. $(PYTHON) scripts/build_graph.py

silver-dataset:
	@PYTHONPATH=. $(PYTHON) scripts/build_silver_dataset.py $(ARGS)

frontend-install:
	@npm --prefix frontend install

frontend:
	@npm --prefix frontend run dev

frontend-build:
	@npm --prefix frontend run build

eval-rag:
	@$(PYTHON) scripts/evaluate_retrieval.py

eval-tactics:
	@$(PYTHON) scripts/evaluate_tactical_queries.py $(ARGS)

eval-players:
	@$(PYTHON) scripts/evaluate_player_queries.py $(ARGS)

eval-v1:
	@PYTHONPATH=. $(PYTHON) scripts/evaluate_v1.py $(ARGS)

eval-fair:
	@PYTHON_DOTENV_DISABLED=1 HF_HUB_OFFLINE=1 $(PYTHON) scripts/evaluate_fair_retrieval.py run $(ARGS)

eval-negatives:
	@PYTHONPATH=. $(PYTHON) scripts/evaluate_v1.py --retrieval-dataset datasets/evaluation/retrieval_negatives_dev_v1.json --output datasets/evaluation/retrieval_negatives_dev_v1_report.json

eval-holdout:
	@PYTHONPATH=. $(PYTHON) scripts/evaluate_v1.py --retrieval-dataset datasets/evaluation/retrieval_queries_holdout_v1.json --output datasets/evaluation/cs2_coach_holdout_v1_fixed_report.json

api:
	@$(UVICORN)

worker:
	@$(CELERY)

dev: infra
	@trap 'kill $$API_PID $$WORKER_PID 2>/dev/null || true' INT TERM EXIT; \
		$(UVICORN) & API_PID=$$!; \
		$(CELERY) & WORKER_PID=$$!; \
		wait $$API_PID $$WORKER_PID

analyze:
	@test -n "$(DEMO)" || (echo "Usage: make analyze DEMO=data/your_match.dem" && exit 1)
	@$(PYTHON) scripts/analyze_local.py "$(DEMO)"

fetch-demos:
	@PYTHONPATH=. $(PYTHON) scripts/fetch_recent_demos.py $(ARGS)

test:
	@$(PYTHON) -m pytest -q

clean:
	@$(COMPOSE) down
