.PHONY: install train dashboard clean

install:
	python -m venv .venv
	.venv/bin/pip install -r requirements.txt

train:
	python -m src.train

dashboard:
	streamlit run app/streamlit_app.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
