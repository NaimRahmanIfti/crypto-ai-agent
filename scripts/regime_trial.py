"""Run the frozen 4h comparison offline. Reject any revision of the original input."""
import json
from evidence_trial import OUTPUT, SYMBOLS, history
from engine.regime_trial import evaluate


def main():
    prior = json.loads((OUTPUT/'trial.json').read_text())
    result = dict(interval='4h', scope='Retrospective only. Reuses the exploratory window.',
                  promotion_allowed=False, results={})
    for symbol in SYMBOLS:
        bars, digest = history(symbol, False)
        old = prior['results'][symbol]
        if old['sha256'] != digest:
            raise ValueError(f"{symbol} history differs from the original trial")
        report = dict(sha256=digest)
        for case, cost in [('normal',15), ('stress',30)]:
            run = evaluate(bars, cost)
            if run['comparison']['confirmed']['metrics'] != old[case]['confirmed']:
                raise ValueError(f"{symbol} control changed")
            report[case] = run
        result['results'][symbol] = report
    (OUTPUT/'regimes.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
