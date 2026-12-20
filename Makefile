# Convenience wrappers. The three commands in the README are the contract;
# these just save typing.

.PHONY: install data train study app test fixture all clean

install:
	pip install -r requirements-dev.txt

data:            ## fetch the real dataset from OpenML
	python scripts/download_data.py

fixture:         ## synthetic stand-in for offline test runs (NEVER a result)
	python scripts/make_synthetic_fixture.py --rows 60000

train:
	python scripts/train.py && python scripts/update_readme_table.py

study:           ## the four leaks, measured
	python scripts/run_leakage_study.py

app:
	streamlit run app.py

test:
	pytest -q

all: data train study

clean:
	rm -rf artifacts/*.joblib artifacts/*.json artifacts/*.parquet reports/*.csv __pycache__
