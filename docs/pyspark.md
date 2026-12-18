# Small offline market-data job

Install Java 17 and optional Python dependencies (separate from the app):

```sh
python -m pip install -r requirements-spark.txt
# macOS, once Java 17 is installed:
export JAVA_HOME=$(/usr/libexec/java_home -v 17)
python scripts/spark_market_summary.py --instruments crypto:BTC stock:SPY
```

The job reads the application's trusted local 5000-bar daily caches, exports a
CSV and writes Parquet returns and summaries under `reports/spark/`. No network
fetch, AWS account, cloud charge or trading side effect is involved. Use `--bars`
if the saved cache was generated with a different requested history length.
Use `--export-only` to export without Spark; `--input path.csv` accepts an existing
CSV with asset,symbol,date,close columns. Use a new `--output` directory for each
run: existing Parquet results are not silently overwritten.

The output includes per-observation simple returns, sample standard deviation,
observation counts and largest calendar gap. Missing dates are not filled.
Stock weekends/holidays and missing observations can create multi-day returns;
these statistics are not annualized volatility, trading P&L or proof of an edge.
Only daily UTC labels are accepted by the cache exporter. Pickle files must be
trusted local files, never arbitrary downloads. Provider adjustment conventions
and historical cache freshness remain those of the source data.

Java requirements: https://spark.apache.org/docs/3.5.7/

Local validation: the CSV export has an automated test. Full Spark execution
requires the optional PySpark package and supported Java runtime; this workstation
had only Java 22/23 and no PySpark when this job was added.
