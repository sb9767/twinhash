# Entry points for the TwinHash artifact. See docs/artifact/README.md.

BASE_PYTHON ?= python3
VENV        ?= .venv
PYTHON      ?= $(VENV)/bin/python

.PHONY: setup harnesses test regen rtl compare clean

setup:
	$(BASE_PYTHON) -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r envs/core.txt
	$(PYTHON) -m pip install --no-deps -e .

harnesses:
	bash third_party/fetch.sh

test:
	$(PYTHON) -m pytest -q

regen:
	PYTHON=$(abspath $(PYTHON)) bash experiments/run_all.sh

rtl:
	TWINHASH_PROCESSED=$(abspath temp/regen/all) PYTHON=$(abspath $(PYTHON)) \
		bash experiments/04_placement/rtl_check/x7_run_all.sh
	$(MAKE) -C src/opt/tb run rand-run

compare:
	$(PYTHON) experiments/common/compare_csv.py results/processed temp/regen/all

clean:
	rm -rf temp/regen temp/x7_rtl temp/opt_tb
