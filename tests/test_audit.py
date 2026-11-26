import time
import numpy as np
import pandas as pd
from engine import data as D
from engine.news import _merge
from engine.model import calibrate
from engine.backtest import perf_stats
from engine.journal import eligible_forecast
from engine.sessions import is_open
from engine.agents.risk import replay
import pytest


def test_unknown_stale_and_future_quotes_fail_closed():
    now = time.time()
    for q in [{'price':100}, {'price':100,'event_ts':now-400}, {'price':100,'event_ts':now+60}]:
        assert not D.quote_is_fresh(q,'crypto',180,now)
    assert D.quote_is_fresh({'price':100,'event_ts':now},'crypto',180,now)


def test_initial_drawdown_and_flat_exit_cost_are_counted():
    r=pd.Series([-.1,-.01,.02]); p=pd.Series([1.,0.,1.]); t=pd.Series([1.,1.,1.])
    m=perf_stats(r,p,t,365)
    assert m['max_drawdown']==pytest.approx(-.109)
    assert m['profit_factor']==pytest.approx(.02/.11)


def test_calibration_reports_disjoint_holdout():
    rng=np.random.default_rng(19)
    p=pd.Series(rng.uniform(.2,.8,500)); f=pd.Series(rng.normal(size=500))
    _,m=calibrate(p,f,.6,horizon=5)
    assert m['train_n']==345 and m['test_n']==150 and m['purge']==5


def test_future_undated_news_not_used():
    now=time.time()
    items=[dict(t=t,title=str(t),tier=1) for t in [0,now+600,now-10]]
    assert len(_merge([items],10))==1


def test_short_replay_history_refused():
    with pytest.raises(ValueError): replay(np.zeros(4),100,90,120,1,10)


def test_holiday_and_early_close():
    assert not is_open(pd.Timestamp('2026-11-26 16:00Z').timestamp())
    assert not is_open(pd.Timestamp('2026-11-27 18:01Z').timestamp())
    assert is_open(pd.Timestamp('2026-11-27 17:59Z').timestamp())


def test_forecasts_after_outcome_are_excluded_without_mutating_history():
    base=dict(kind='ml',asset='crypto',interval='1d',res_interval='1d',bar_ts=1704067200,target_ts=1704153600)
    df=pd.DataFrame([{**base,'created':1704153601},{**base,'created':1704240001}])
    assert eligible_forecast(df).tolist()==[True,False]


def test_bls_missing_values_are_not_zero(monkeypatch):
    from engine import macro
    class Response:
        def json(self):
            return {'status':'REQUEST_SUCCEEDED','Results':{'series':[{'data':[
                {'year':'2026','period':'M10','value':'-'},
                {'year':'2026','period':'M09','value':'4.1'},
                {'year':'2026','period':'M13','value':'4.0'}]}]}}
    monkeypatch.setattr(macro.requests,'get',lambda *a,**kw: Response())
    s=macro._bls('test')(None)
    assert len(s)==1 and s.iloc[0]==4.1


def test_shadow_drawdown_has_no_invented_capital():
    from engine.performance import paper_report
    r=paper_report([dict(book='shadow',status='CLOSED',pnl=-50,closed=1,cost=2)])
    assert r['books']['shadow']['realized_max_drawdown'] is None
    assert r['books']['shadow']['pnl']==-50


def test_future_candle_not_fresh():
    now=time.time()
    assert not D.freshness('crypto','1m',now,now)['fresh']


def test_missing_benchmark_returns_are_not_repeated():
    from engine.features import add_market_context
    idx=pd.date_range('2026-01-01',periods=90,tz='UTC')
    own=pd.DataFrame({'close':np.linspace(100,200,90)},index=idx)
    bench=own.drop(idx[75])
    out=add_market_context(pd.DataFrame({'base':1.},index=idx),bench,own)
    assert np.isnan(out.loc[idx[75],'bench_ret_5'])
    assert np.isnan(out.loc[idx[75],'bench_trend'])


def test_cost_sizing_and_audit_agree(tmp_path,monkeypatch):
    from engine.agents import config
    from engine.agents.base import Signal
    from engine.agents.risk import SizingAgent
    from engine.agents.oversight import AuditAgent
    monkeypatch.setattr(config,'PATH',str(tmp_path/'risk.json'))
    s=Signal('TEST','crypto','LONG','test','1d','audit')
    for k,v in [('entry',100),('stop',95),('target_1',110)]: s.set(k,v,'test price')
    SizingAgent().run([s]); AuditAgent().run([s])
    assert not s.context.get('audit_failures')
    assert s.get('planned_risk')<=100


def test_pending_fill_rechecks_account_loss_limit(tmp_path,monkeypatch):
    from engine.agents import config
    from engine.agents.paper import PaperAgent
    monkeypatch.setattr(config,'STATE',str(tmp_path))
    monkeypatch.setattr(config,'PATH',str(tmp_path/'risk.json'))
    p=PaperAgent()
    monkeypatch.setattr(p,'realised_pnl',lambda: (-400,-400))
    trade={'id':'pending','setup':'test','side':'LONG','stop':95.,'target':110.,
           'qty':10.,'asset':'crypto','book':'account','planned_risk':53.,'status':'PENDING'}
    p._open(trade,100.,time.time())
    assert trade['status']=='CANCELLED'
    assert 'loss limit' in trade['exit_reason']


def test_weekly_stock_freshness_waits_for_week_end():
    # Stock weekly bars are right-labelled on Friday.
    label=pd.Timestamp('2026-11-13',tz='UTC').timestamp()
    assert D.freshness('stock','1w',label,pd.Timestamp('2026-11-18 18:00Z').timestamp())['fresh']
    assert not D.freshness('stock','1w',label,pd.Timestamp('2026-11-20 22:00Z').timestamp())['fresh']
