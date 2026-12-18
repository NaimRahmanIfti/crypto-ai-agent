import time
from unittest.mock import patch
import pandas as pd
from engine.market_evidence import LiquidityVolumeAgent, NewsEvidenceAgent

def frame():
    end=pd.Timestamp.now(tz='UTC').floor('h')-pd.Timedelta(hours=1)
    df=pd.DataFrame({'open':100.,'high':102.,'low':98.,'close':100.,'volume':100.},index=pd.date_range(end=end,periods=21,freq='h'))
    df.iloc[-1]=[100,101,97,99,200]
    return df

def test_sweep_excludes_current_range_and_volume():
    with patch('engine.market_evidence.D.freshness',return_value={'fresh':True}):
        r=LiquidityVolumeAgent().run(frame(),'crypto','1h')
    assert r['status']=='REVIEW' and r['relative_volume']==2
    assert r['levels']['prior_low']==98 and r['invalidation']==97

def test_ambiguous_missing_and_forming_wait():
    agent=LiquidityVolumeAgent(); df=frame()
    with patch('engine.market_evidence.D.freshness',return_value={'fresh':True}):
        df.iloc[-1,1]=103
        assert agent.run(df,'crypto','1h')['direction'] is None
        df.iloc[-1,4]=float('nan')
        assert agent.run(df,'crypto','1h')['status']=='WAIT'
        assert agent.run(frame(),'crypto','1h',now=frame().index[-1].timestamp())['status']=='WAIT'

def test_news_requires_receipt_and_rejects_future():
    now=time.time(); agent=NewsEvidenceAgent()
    assert agent.run({'items':[{'t':now-10}]},now)['status']=='UNAVAILABLE'
    assert agent.run({'items':[{'t':now+10,'first_seen_at':now}]},now)['status']=='UNAVAILABLE'
    assert agent.run({'items':[{'t':now-10,'first_seen_at':now-5,'title':'Example'}]},now)['status']=='CONTEXT'
