.PHONY: install test fast train serve
install:
	pip install -r requirements.txt
test:
	pytest -q
fast:            ## ~1 min: popularity + ItemKNN + EASE + LightGBM ranker
	python scripts/run_experiment.py --config configs/fast.yaml --out results/fast
train:           ## full run incl. SASRec (CPU, roughly 30-90 min)
	python scripts/run_experiment.py --config configs/default.yaml --out results/full
serve:
	uvicorn recsys.serve:app --app-dir src --port 8000
