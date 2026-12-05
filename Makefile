.PHONY: run test bench verify-log docker-run

IMAGE_NAME ?= voiceguard:latest

ifeq ($(OS),Windows_NT)
  ifneq ("$(wildcard .venv/Scripts/python.exe)","")
    PYTHON := .venv/Scripts/python.exe
  else
    PYTHON := python
  endif
else
  ifneq ("$(wildcard .venv/bin/python)","")
    PYTHON := .venv/bin/python
  else
    PYTHON := python
  endif
endif

export PYTHONPATH := src

run:
	$(PYTHON) -m voiceguard.cli run

test:
	$(PYTHON) -m pytest

bench:
	$(PYTHON) -m voiceguard.cli bench

verify-log:
	$(PYTHON) -m voiceguard.cli verify-log

docker-run:
	docker build -t $(IMAGE_NAME) .
	docker run --rm $(IMAGE_NAME)
