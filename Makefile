PYTHON = python
PIP = pip

install:
	$(PIP) install -r requirements.txt

train_lr:
	$(PYTHON) -m src.train_lr

train_lgbm:
	$(PYTHON) -m src.train_lgbm

eval:
	$(PYTHON) -m src.evaluate

serve:
	uvicorn src.serve:app --host localhost --port 8000

test:
	$(PYTHON) -m pytest tests/
