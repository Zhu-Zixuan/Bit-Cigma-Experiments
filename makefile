# Copyright (c) 2024 ZHU ZiXuan
# SPDX-License-Identifier: MIT


PYTHON ?= python


PROJ_ROOT := $(shell pwd)
PROJ_NAME := bit-cigma-experiment


.DEFAULT_GOAL := help


include container/container.mk



install_cigmasim:
	uv pip install --no-cache --system -r pyproject.toml
	uv cache clean

uninstall_cigmasim:
	uv pip uninstall --system cigma-sim
	uv cache clean


# --- develop ---

ALL_PYTHON_DIR := experiment

RUFF_FORMAT_UNSAFE_FIX_RULES := ANN201,ANN204,B007,D212,D400,D403,I001,PERF102,SIM118,TID252,UP007

.PHONY: format
format: ## Run `ruff` formatter with auto fix
	ruff format $(ALL_PYTHON_DIR)
	ruff check --fix-only $(ALL_PYTHON_DIR)
	ruff check --fix-only $(ALL_PYTHON_DIR) --unsafe-fixes --select $(RUFF_FORMAT_UNSAFE_FIX_RULES)

.PHONY: lint
lint: format ## Run `ruff` linter
	ruff check $(ALL_PYTHON_DIR) 2>&1 | tee ruff_report.log

.PHONY: check
check: ## Run `mypy` static analysis
	mypy $(ALL_PYTHON_DIR) 2>&1 | tee mypy_report.log


# --- Experiments ---

TORCH_ENV := TORCHINDUCTOR_COMPILE_THREADS=`nproc`
# TORCH_ENV := TORCHINDUCTOR_COMPILE_THREADS=`nproc` TORCH_LOGS="output_code"
# TORCH_ENV := TORCHINDUCTOR_COMPILE_THREADS=`nproc` TORCHDYNAMO_VERBOSE=1 TORCH_LOGS="+dynamic"
# TORCH_ENV := TORCHINDUCTOR_COMPILE_THREADS=`nproc` TORCH_LOGS="recompiles"

DBG_OPTS := --compile-only

flickr_8k_path := datasets/Flickr8k
flickr_8k_split := test

wmt14_de_en_path := datasets/wmt14/de-en
wmt14_de_en_split := test


RUN_ALEXNET_SIM     := $(TORCH_ENV) python -m experiment.alexnet      $(DBG_OPTS) --device cuda --batch-size 4 --data $(flickr_8k_path)   --split $(flickr_8k_split)
RUN_MOBILENETV3_SIM := $(TORCH_ENV) python -m experiment.mobilenet_v3 $(DBG_OPTS) --device cuda --batch-size 8 --data $(flickr_8k_path)   --split $(flickr_8k_split)
RUN_RESNET152_SIM   := $(TORCH_ENV) python -m experiment.resnet152    $(DBG_OPTS) --device cuda --batch-size 4 --data $(flickr_8k_path)   --split $(flickr_8k_split)
RUN_VGG16_SIM       := $(TORCH_ENV) python -m experiment.vgg16        $(DBG_OPTS) --device cuda --batch-size 1 --data $(flickr_8k_path)   --split $(flickr_8k_split)
RUN_T5_SIM          := $(TORCH_ENV) python -m experiment.t5           $(DBG_OPTS) --device cuda --batch-size 1 --data $(wmt14_de_en_path) --split $(wmt14_de_en_split)


.PHONY: prepare_data
prepare_data: ## Download Flickr8k and WMT14 datasets
	$(PYTHON) scripts/download_datasets.py --flickr8k datasets/Flickr8k --wmt14 datasets/wmt14/de-en


# --- Compare Experiments ---

ALL_COMPARE_TARGETS := run_alexnet_cycle run_mobilenetv3_cycle run_resnet152_cycle run_vgg16_cycle run_t5_cycle run_t5_value trim_compile_log

.PHONY: run_all_compare $(ALL_COMPARE_TARGETS)
run_all_compare: $(ALL_COMPARE_TARGETS) ## Run all compare simulation

run_alexnet_cycle: ## Run cycle simulation on AlexNet model
	$(RUN_ALEXNET_SIM) --data-type i16q12 --cycle --arch cigma
	$(RUN_ALEXNET_SIM) --data-type i16q12 --cycle --arch dwp
	$(RUN_ALEXNET_SIM) --data-type i16q12 --cycle --arch dwp_intra
	$(RUN_ALEXNET_SIM) --data-type i16q12 --cycle --arch pragmatic
	$(RUN_ALEXNET_SIM) --data-type i16q12 --cycle --arch tactical
	$(RUN_ALEXNET_SIM) --data-type i16q12 --cycle --arch tetris

run_mobilenetv3_cycle: ## Run cycle simulation on MobileNetV3 model
	$(RUN_MOBILENETV3_SIM) --data-type i16q12 --cycle --arch cigma
	$(RUN_MOBILENETV3_SIM) --data-type i16q12 --cycle --arch dwp
	$(RUN_MOBILENETV3_SIM) --data-type i16q12 --cycle --arch dwp_intra
	$(RUN_MOBILENETV3_SIM) --data-type i16q12 --cycle --arch pragmatic
	$(RUN_MOBILENETV3_SIM) --data-type i16q12 --cycle --arch tactical
	$(RUN_MOBILENETV3_SIM) --data-type i16q12 --cycle --arch tetris

run_resnet152_cycle: ## Run cycle simulation on ResNet-152 model
	$(RUN_RESNET152_SIM) --data-type i16q12 --cycle --arch cigma
	$(RUN_RESNET152_SIM) --data-type i16q12 --cycle --arch dwp
	$(RUN_RESNET152_SIM) --data-type i16q12 --cycle --arch dwp_intra
	$(RUN_RESNET152_SIM) --data-type i16q12 --cycle --arch pragmatic
	$(RUN_RESNET152_SIM) --data-type i16q12 --cycle --arch tactical
	$(RUN_RESNET152_SIM) --data-type i16q12 --cycle --arch tetris

run_vgg16_cycle: ## Run cycle simulation on VGG-16 model
	$(RUN_VGG16_SIM) --data-type i16q12 --cycle --arch cigma
	$(RUN_VGG16_SIM) --data-type i16q12 --cycle --arch dwp
	$(RUN_VGG16_SIM) --data-type i16q12 --cycle --arch dwp_intra
	$(RUN_VGG16_SIM) --data-type i16q12 --cycle --arch pragmatic
	$(RUN_VGG16_SIM) --data-type i16q12 --cycle --arch tactical
	$(RUN_VGG16_SIM) --data-type i16q12 --cycle --arch tetris

run_t5_cycle: ## Run cycle simulation on T5 model
	$(RUN_T5_SIM) --data-type fp32 --cycle --arch cigma
	$(RUN_T5_SIM) --data-type fp32 --cycle --arch bitlet

run_t5_value: ## Run value simulation on T5 model
	$(RUN_T5_SIM) --data-type fp32 --value --arch cigma
	$(RUN_T5_SIM) --data-type fp32 --value --arch bitlet


# --- Sweep Experiments ---

ALL_SWEEP_TARGETS := run_sweep_encode run_sweep_window run_sweep_product_width run_sweep_segment

.PHONY: run_all_sweep $(ALL_SWEEP_TARGETS)
run_all_sweep: $(ALL_SWEEP_TARGETS) ## Run all sweep simulation

run_sweep_encode: ## Run encode sweep
	$(RUN_ALEXNET_SIM)     --data-type i16q12 --cycle --arch cigma --sweep-mode encode
	$(RUN_MOBILENETV3_SIM) --data-type i16q12 --cycle --arch cigma --sweep-mode encode
	$(RUN_RESNET152_SIM)   --data-type i16q12 --cycle --arch cigma --sweep-mode encode
	$(RUN_VGG16_SIM)       --data-type i16q12 --cycle --arch cigma --sweep-mode encode
	$(RUN_T5_SIM)          --data-type fp16   --cycle --arch cigma --sweep-mode encode
	$(RUN_T5_SIM)          --data-type bf16   --cycle --arch cigma --sweep-mode encode
	$(RUN_T5_SIM)          --data-type fp32   --cycle --arch cigma --sweep-mode encode

run_sweep_window: ## Run window sweep
	$(RUN_ALEXNET_SIM)     --data-type i16q12 --cycle --arch cigma --sweep-mode window
	$(RUN_MOBILENETV3_SIM) --data-type i16q12 --cycle --arch cigma --sweep-mode window
	$(RUN_RESNET152_SIM)   --data-type i16q12 --cycle --arch cigma --sweep-mode window
	$(RUN_VGG16_SIM)       --data-type i16q12 --cycle --arch cigma --sweep-mode window
	$(RUN_T5_SIM)          --data-type fp16   --cycle --arch cigma --sweep-mode window
	$(RUN_T5_SIM)          --data-type bf16   --cycle --arch cigma --sweep-mode window
	$(RUN_T5_SIM)          --data-type fp32   --cycle --arch cigma --sweep-mode window

run_sweep_product_width: ## Run product width sweep
	$(RUN_T5_SIM) --data-type fp16 --value --arch cigma --sweep-mode product_width
	$(RUN_T5_SIM) --data-type bf16 --value --arch cigma --sweep-mode product_width
	$(RUN_T5_SIM) --data-type fp32 --value --arch cigma --sweep-mode product_width

run_sweep_segment: ## Run segment sweep
	$(RUN_T5_SIM) --data-type fp16 --value --arch cigma --sweep-mode segment
	$(RUN_T5_SIM) --data-type bf16 --value --arch cigma --sweep-mode segment
	$(RUN_T5_SIM) --data-type fp32 --value --arch cigma --sweep-mode segment


# --- Debug ---

report_all_shape: ## Report tensor shape information of all GeMM
	$(RUN_ALEXNET_SIM)     --data-type i16q12 --arch cigma --log-level DEBUG
	$(RUN_RESNET152_SIM)   --data-type i16q12 --arch cigma --log-level DEBUG
	$(RUN_MOBILENETV3_SIM) --data-type i16q12 --arch cigma --log-level DEBUG
	$(RUN_VGG16_SIM)       --data-type i16q12 --arch cigma --log-level DEBUG
	$(RUN_T5_SIM)          --data-type fp32   --arch cigma --log-level DEBUG

trim_compile_log: ## Trim the leading info in compile log
	sed -i -E 's/^.*\[[0-9]+\/[0-9]+\] \[__output_code\] //' compile.log/*/*.log


# --- Help Info ---

.PHONY: help
help: ## Show available targets and their help messages
	@echo "Usage: make <target>"
	@awk 'BEGIN {FS = ": .*## "; i = 0; max_len = 0; file = ""} \
		/^[a-zA-Z0-9_-]+:.*?## / { \
			targets[i] = $$1; help_msgs[i] = $$2; files[i] = FILENAME; len = length($$1); \
			if (len > max_len) max_len = len; \
			i++; \
		} END { \
			for (j = 0; j < i; j++) { \
				if (files[j] != file) { \
					file = files[j]; \
					# printf "\n\033[33m%s:\033[0m\n", file; \
					printf "\n"; \
				} \
				printf "  \033[36m%-" max_len "s\033[0m %s\n", targets[j], help_msgs[j]; \
			} \
		}' $(MAKEFILE_LIST)


# --- Cleaning ---

.PHONY: clean
clean: ## Clean up cache and temporary files
	rm -rf .*_cache *.log site .coverage htmlcov log
	rm -rf ~/.triton/cache /tmp/torchinductor_*
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
