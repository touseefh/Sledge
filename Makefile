PYTHON ?= python
FILE ?=

.PHONY: help install extract test eval-confidence

help:
	@echo "Available targets:"
	@echo "  make install                     Install Python dependencies"
	@echo "  make extract FILE=path/to/file   Extract change-order JSON from a .pdf or .txt file"
	@echo "  make test                        Run automated test suite"
	@echo "  make eval-confidence             Run confidence calibration evaluation on samples"

install:
	$(PYTHON) -m pip install -r requirements.txt

extract:
ifndef FILE
	$(error FILE is required. Usage: make extract FILE=samples/change_order_001.txt)
endif
	@$(PYTHON) -m app.main "$(FILE)"

test:
	$(PYTHON) -m pytest -v

eval-confidence:
	$(PYTHON) -m scripts.evaluate_confidence
