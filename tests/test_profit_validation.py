import copy
import json

import numpy as np
import pytest

from engine.profit_validation import net, compare, matched
from scripts import verify_observations as audit


def test_round_trip_and_no_trade():
    assert net(.1, 15) == pytest.approx(.1-.0015*2.1)
    with pytest.raises(ValueError):
        net(float('nan'),15)
    row = dict(time=1, exit_time=2, regime='up', fixed=False, proposed=True)
    row['return'] = -.1
    x = compare([row],15,1)
    assert x['fixed']['compounded']==0 and x['fixed']['win_rate'] is None
    assert x['proposed']['expectancy']==pytest.approx(-.10285)
    assert x['delta']['interval'] is None
    with pytest.raises(ValueError):
        compare([row,row],15,1)
    assert compare([],15,1) is None


def test_matched_control_conditions_on_regime():
    values = np.array([.1,.2,-.5,-.4])
    flags = np.array([True,True,False,False])
    result = matched(values,flags,['up','up','down','down'])
    for key in ('median','low','high'):
        assert result[key] == pytest.approx(.075)


def fixture():
    info = dict(slot=2,history_hash='hash',bar_close=50,available_at=90,quote=dict(received_at=99))
    d = dict(inputs=info,versions=dict(data='hash'),price=100,observed_at=95,symbol='BTC',
             target_at=200,side='LONG',strategy_id='fixed',regime='range')
    o = dict(status='resolved',price=105,observed_at=202,evidence=dict(received_at=203))
    a = dict(created=100,recorded=204,d=d,outcome=o)
    b = copy.deepcopy(a)
    b.update(parent='fixed')
    b['d'].update(side='NO_TRADE',strategy_id='test')
    obs = dict(history='hash',entry_confirmed=True,exit_confirmed=True,
               first_after_inputs=dict(price=100,time=91),
               first_after_record=dict(price=102,time=101),first_after_target=dict(price=103,time=201))
    return dict(champion=a,challenger=b),obs


def test_post_record_reference_and_timing():
    group, obs = fixture()
    status,row = audit.assess(group,obs)
    assert status['status']=='verified'
    assert row['return']==pytest.approx(103/102-1)
    assert row['fixed'] and not row['proposed']
    for field, value in [('entry_confirmed',False), ('history','revision'),
                         ('exit_confirmed',False),('first_after_record',dict(price=80,time=98))]:
        assert audit.assess(group,{**obs,field:value})[1] is None
    group['champion']['recorded']=501
    assert audit.assess(group,obs)[1] is None
    group['champion']['outcome']['status']='excluded'
    assert audit.assess(group,obs)[0]['status']=='excluded'
    assert audit.assess(group,obs)[1] is None


def test_no_backfill_and_revision_quarantine(tmp_path):
    group, obs = fixture()
    rules = audit.protocol()
    slot = rules['first_slot']
    pairs = {('BTC',slot):group}
    def run():
        return audit.audit(pairs,rules,tmp_path,False)['prospective']['BTC']['verified']
    assert run()==0
    folder = tmp_path/f'BTC-{slot}'
    (folder/'1.json').write_text(json.dumps(obs))
    assert run()==1
    (folder/'2.json').write_text(json.dumps({**obs,'history':'changed'}))
    (folder/'3.json').write_text(json.dumps(obs))
    assert run()==0


def test_exchange_timestamp_rounds_forward(monkeypatch):
    def fetch(url, params, timeout):
        assert params['startTime']==1001
        return [dict(T=1001,a=1,p='2.5')]
    monkeypatch.setattr(audit.data,'_get',fetch)
    assert audit.event('ETHUSDT',1.0001)['time']==1.001
