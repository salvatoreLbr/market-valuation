lint:
	uv run ruff format src tests
	uv run ruff check --fix src tests

webapp:
	streamlit run src/market_valuation/app.py

security-check:
	mkdir -p temp
	uv pip compile pyproject.toml --python-version 3.14 --generate-hashes -o temp/requirements.txt
	- uvx --python 3.14 pysentry-rs --format json --output temp/pysentry_check.json temp/
	@uv run --no-project --python 3.14 scripts/pysentry_summary.py temp/pysentry_check.json
	- uvx --python 3.14 pip-audit --disable-pip --format json -r temp/requirements.txt --output temp/pip_audit_check.json
	@uv run --no-project --python 3.14 scripts/pip_audit_summary.py temp/pip_audit_check.json
