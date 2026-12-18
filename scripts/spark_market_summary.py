"""Small offline Spark job over trusted local daily market caches.

Exports selected cache files to CSV without fetching data. Spark computes
close-to-close simple returns and per-symbol sample volatility (not annualized).
"""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def export_cache(cache, output, instruments, bars=5000):
    import pandas as pd
    frames = []
    for asset, symbol in instruments:
        key = f'{asset}:{symbol}:1d:{bars}'
        source = Path(cache)/(hashlib.sha1(key.encode()).hexdigest()+'.pkl')
        if not source.exists():
            raise ValueError(f'Missing daily cache: {key}. Run the app analysis first.')
        # Only load this application's trusted local pickle files.
        df = pd.read_pickle(source)
        if 'synthetic' in str(df.attrs.get('provider','')).lower():
            raise ValueError('Synthetic history cannot be exported as market observations')
        if df.index.has_duplicates or not df.index.is_monotonic_increasing:
            raise ValueError(f'Unsorted or duplicate timestamps: {symbol}')
        close = pd.to_numeric(df['close'], errors='coerce')
        if close.isna().any() or not ((close > 0) & (close < float('inf'))).all():
            raise ValueError(f'Invalid close prices: {symbol}')
        dates = pd.to_datetime(df.index, utc=True)
        if not (dates == dates.normalize()).all():
            raise ValueError('Expected daily UTC candle labels')
        frames.append(pd.DataFrame({'asset':asset, 'symbol':symbol,
            'date':dates.strftime('%Y-%m-%d'), 'close':close.to_numpy()}))
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)


def summarize(spark, input_path):
    from pyspark.sql import functions as F, Window
    schema = 'asset STRING, symbol STRING, date DATE, close DOUBLE'
    data = spark.read.option('header',True).option('mode','FAILFAST').schema(schema).csv(str(input_path))
    invalid = data.filter(F.col('asset').isNull() | ~F.col('asset').isin('crypto','stock') |
        F.col('symbol').isNull() | (F.length('symbol') == 0) | F.col('date').isNull() |
        F.col('close').isNull() | F.isnan('close') | (F.col('close') <= 0) |
        (F.col('close') == float('inf')))
    if invalid.limit(1).count(): raise ValueError('Invalid market observation')
    if data.groupBy('asset','symbol','date').count().filter('count > 1').limit(1).count():
        raise ValueError('Duplicate daily observation')
    window = Window.partitionBy('asset','symbol').orderBy('date')
    returns = data.withColumn('previous_close', F.lag('close').over(window)).withColumn(
        'gap_days', F.datediff('date', F.lag('date').over(window))).withColumn(
        'return', F.col('close')/F.col('previous_close')-1)
    summary = returns.groupBy('asset','symbol').agg(
        F.count('*').alias('observations'), F.count('return').alias('returns'),
        F.min('date').alias('first_date'), F.max('date').alias('last_date'),
        F.avg('return').alias('mean_observation_return'),
        F.stddev_samp('return').alias('sample_observation_volatility'),
        F.max('gap_days').alias('max_gap_days'))
    return returns, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default=str(ROOT/'.cache'))
    parser.add_argument('--instruments', nargs='+', default=['crypto:BTC','stock:SPY'])
    parser.add_argument('--bars', type=int, default=5000)
    parser.add_argument('--input', help='Use an existing asset,symbol,date,close CSV instead of exporting caches')
    parser.add_argument('--output', default=str(ROOT/'reports/spark'))
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    output = Path(args.output); output.mkdir(parents=True,exist_ok=True)
    source = Path(args.input) if args.input else output/'candles.csv'
    if not args.input:
        instruments = [tuple(value.split(':',1)) for value in args.instruments]
        if any(len(x)!=2 or x[0] not in ('crypto','stock') for x in instruments):
            parser.error('Use crypto:BTC or stock:SPY instrument syntax')
        export_cache(args.cache,source,instruments,args.bars)
    if args.export_only: return
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.master('local[2]').appName('QuantMarketSummary').config(
        'spark.sql.session.timeZone','UTC').config('spark.sql.shuffle.partitions','2').getOrCreate()
    try:
        returns, summary = summarize(spark,source)
        returns.write.mode('errorifexists').parquet(str(output/'returns'))
        summary.write.mode('errorifexists').parquet(str(output/'summary'))
        summary.orderBy('asset','symbol').show(truncate=False)
    finally:
        spark.stop()

if __name__ == '__main__': main()
