PROJECT_NAME := rag-against-the-machine
SRC_DIR      := src

CURRENT_USER := $(shell id -un)
GOINFRE_BASE := /goinfre/$(CURRENT_USER)
USE_GOINFRE  := $(shell test -d /goinfre && { [ -w /goinfre ] || [ -w "$(GOINFRE_BASE)" ]; } && echo yes)

ifeq ($(USE_GOINFRE),yes)
export UV_CACHE_DIR          := $(GOINFRE_BASE)/.cache/uv
export UV_PYTHON_INSTALL_DIR := $(GOINFRE_BASE)/.local/share/uv/python
export HF_HOME               := $(GOINFRE_BASE)/.cache/huggingface
ifeq ($(filter /goinfre/%,$(CURDIR)),)
export UV_PROJECT_ENVIRONMENT := $(GOINFRE_BASE)/$(PROJECT_NAME)/.venv
endif
endif

install:
ifeq ($(USE_GOINFRE),yes)
	@mkdir -p "$(UV_CACHE_DIR)" "$(UV_PYTHON_INSTALL_DIR)" "$(HF_HOME)"
ifneq ($(UV_PROJECT_ENVIRONMENT),)
	@mkdir -p "$(dir $(UV_PROJECT_ENVIRONMENT))"
endif
endif
	uv sync

run:
	uv run python src/__main__.py

debug:
	uv run python -m pdb -m src


clean:
	@rm -rf src/__pycache* src/*/__pycache* .mypy_cache

lint:
	uv run flake8 src
	uv run mypy --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs src
