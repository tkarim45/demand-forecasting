PY ?= ~/miniconda3/envs/personal/bin/python
PIP ?= ~/miniconda3/envs/personal/bin/pip
.PHONY: install data backtest serve test
install:
	$(PIP) install -e ".[all]"
data:
	$(PY) -m dforecast.data
backtest:
	$(PY) -m dforecast.backtest
serve:
	$(PY) -m uvicorn api.main:app --reload --port 8000
test:
	$(PY) -m pytest -q
