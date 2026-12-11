#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = mlops-practice
# Use uv from PATH; fall back to the location where the official installer puts it.
UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Set up the environment from scratch: uv, Python, all deps and git pre-commit hooks
.PHONY: setup
setup:
	@command -v $(UV) >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	$(UV) sync --locked
	$(UV) run --locked pre-commit install --install-hooks


## Run all checks (style and types) without modifying files
.PHONY: check
check:
	$(UV) run --locked ruff check
	$(UV) run --locked ruff format --check
	$(UV) run --locked mypy


## Auto-fix lint issues and reformat code (modifies files)
.PHONY: format
format:
	$(UV) run --locked ruff check --fix
	$(UV) run --locked ruff format


## Start the local S3 storage and create the bucket (creates .env from .env.example if missing)
.PHONY: s3-up
s3-up:
	@test -f .env || { cp .env.example .env && echo "Created .env from .env.example"; }
	docker compose up -d --wait s3
	docker compose run --rm create-bucket


## Stop the local S3 storage (data stays in the named volume)
.PHONY: s3-down
s3-down:
	docker compose down


## Download the CIFAR-10 archive and store it unchanged in S3 raw/ (idempotent)
.PHONY: ingest
ingest:
	$(UV) run --locked python -m mlops_practice.ingest


## Build the training image and start S3 and the MLflow tracking server
.PHONY: infra-up
infra-up:
	@test -f .env || cp .env.example .env
	GIT_COMMIT="$$(git rev-parse HEAD)" docker compose build train mlflow
	docker compose up -d --wait mlflow


## Run the baseline and grid, starting a training container for each run
CONFIG ?= configs/grid.json
.PHONY: experiments
experiments:
	GIT_COMMIT="$$(git rev-parse HEAD)" docker compose build train
	$(UV) run --locked python -m mlops_practice.grid "$(CONFIG)"


## Stop the experiment infrastructure and keep datasets, runs and models
.PHONY: infra-down
infra-down:
	docker compose down


## Build the processed dataset from raw/ and publish it to S3 (VERSION, SEED, VAL_SIZE)
VERSION ?= v1
SEED ?= 42
VAL_SIZE ?= 5000
.PHONY: data
data:
	$(UV) run --locked python -m mlops_practice.publish --version $(VERSION) --check
	$(UV) run --locked python -m mlops_practice.download
	$(UV) run --locked python -m mlops_practice.convert
	$(UV) run --locked python -m mlops_practice.split --val-size $(VAL_SIZE) --seed $(SEED)
	$(UV) run --locked python -m mlops_practice.stats
	$(UV) run --locked python -m mlops_practice.publish --version $(VERSION)


SERVING_CONFIG ?= ./configs/serving.json
EXPORT_STORAGE ?= s3-up
VERIFY_ARGS ?=
LOAD_ARGS ?=

## Export the selected S3 checkpoint and validate its ONNX graph on CPU
.PHONY: export
export: $(EXPORT_STORAGE)
	$(UV) run --locked python -m mlops_practice.export --config "$(SERVING_CONFIG)"

## Start Triton and the image API, reloading the current export
.PHONY: serve-up
serve-up: s3-up
	@test -f data/processed/serving/stats.json || { echo "Run make export first"; exit 1; }
	SERVING_CONFIG="$(SERVING_CONFIG)" docker compose up -d --build --force-recreate --wait triton api

## Compare the deployed version with the HW3 test metrics
.PHONY: verify
verify:
	$(UV) run --locked python -m mlops_practice.verify --config "$(SERVING_CONFIG)" $(VERIFY_ARGS)

## Measure end-to-end latency and throughput using real test images
.PHONY: load-test
load-test:
	$(UV) run --locked python -m mlops_practice.load_test --config "$(SERVING_CONFIG)" $(LOAD_ARGS)

## Stop the serving stack and experiment infrastructure, preserving stored artifacts
.PHONY: serve-down
serve-down:
	docker compose --profile serving stop

## Start the demo, prediction API and Triton with the exported model and examples
.PHONY: demo-up
demo-up:
	@test -s data/processed/serving/demo.json || { echo "Run make export first"; exit 1; }
	SERVING_CONFIG="$(SERVING_CONFIG)" docker compose up -d --build --force-recreate --wait triton api demo

## Stop the demo, prediction API and Triton
.PHONY: demo-down
demo-down:
	docker compose stop demo api triton

## Delete all compiled Python files and tool caches
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf .mypy_cache .ruff_cache


#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z0-9_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

.PHONY: help
help:
	@$(UV) run --no-project python -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
