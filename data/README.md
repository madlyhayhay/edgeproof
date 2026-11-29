# Your price data goes here

Drop CSV, TXT, TSV, `.csv.gz` or parquet files in this folder and pick
**Files in the data/ folder** in the dashboard. There is no size limit here
(uploads through the browser are capped at 2 GB).

Everything in this folder except this README is ignored by git, so your data
is never committed by accident.

One file per symbol. The symbol is taken from the start of the file name
(`XAUUSD_M1_2020.csv` -> `XAUUSD`), and it selects a matching broker preset
when there is one.

See the main README for the supported export formats and the timezone setting.
