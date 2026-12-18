"""Rebuild one-bar probabilities offline from the locked Binance histories."""
import json
from evidence_trial import OUTPUT, SYMBOLS, history
from engine.features import add_market_context, build_features, make_target
from engine.model import ModelConfig, walk_forward


def forecasts():
    prior = json.loads((OUTPUT / 'trial.json').read_text())
    bench = None
    for symbol in SYMBOLS:
        df, digest = history(symbol, False)
        if digest != prior['results'][symbol]['sha256']:
            raise ValueError(f'{symbol} history changed')
        X = add_market_context(build_features(df), bench, df)
        wf = walk_forward(X, make_target(df, 1), ModelConfig(horizon=1, min_train=750, step=150))
        if symbol == 'BTC':
            bench = df
        yield symbol, digest, df.index[6300], wf


def main():
    from engine.calibration_audit import audit
    from engine.model import lgb
    result = dict(scope='Retrospective 4h next-close direction', promotion_allowed=False,
                  lightgbm=lgb is not None, results={})
    for symbol, digest, start, wf in forecasts():
        split = int(wf.proba.index.searchsorted(start))
        test = wf.proba.index[split:]
        if len(test) != 2699 or test[0] != start or not wf.proba.index.equals(wf.fwd.index):
            raise ValueError('Forecast coverage changed')
        result['results'][symbol] = dict(sha256=digest, start=start.isoformat(),
            last_forecast=test[-1].isoformat(), **audit(wf.proba, wf.fwd > 0, split))
    (OUTPUT / 'calibration.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
