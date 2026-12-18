"""Compare the fixed desk and frozen learning proposal on the same spot history."""
import json
from evidence_trial import OUTPUT, SYMBOLS, history
from learning_trial import observations
from engine.controlled_learning import TRAIN, TEST, review
from engine.challenge import compare


def main():
    frozen = json.loads((OUTPUT/'learning.json').read_text())
    results = {}
    for symbol in SYMBOLS:
        df, digest = history(symbol, False)
        prior = frozen[symbol]
        if prior['sha256'] != digest:
            raise ValueError(f'{symbol} history changed')
        rows = observations(df, stop=len(df)-11)
        proposal = review(rows[:TRAIN])
        if (proposal.get('fingerprint') != prior['fingerprint']
                or proposal['changes'] != prior['changes'] or not proposal['changes']
                or proposal['cutoff'] >= rows[TRAIN]['start']):
            raise ValueError(f'{symbol} training snapshot or proposal changed')
        results[symbol] = dict(sha256=digest, fingerprint=proposal['fingerprint'],
                               changes=proposal['changes'])
        for label, subset in [('original', rows[TRAIN:TRAIN+TEST]), ('later', rows[TRAIN+TEST:])]:
            results[symbol][label] = compare(df, subset, proposal['changes'])
    (OUTPUT/'challenge.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
