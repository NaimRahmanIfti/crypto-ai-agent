import hashlib
import pandas as pd
import pytest
from scripts.spark_market_summary import export_cache

def test_export_preserves_prices_and_rejects_invalid(tmp_path):
    path=tmp_path/(hashlib.sha1(b'crypto:BTC:1d:5000').hexdigest()+'.pkl')
    df=pd.DataFrame({'close':[100.,110.,99.]},index=pd.date_range('2025-01-01',periods=3,tz='UTC'))
    df.to_pickle(path)
    export_cache(tmp_path,tmp_path/'out.csv',[('crypto','BTC')])
    assert pd.read_csv(tmp_path/'out.csv')['close'].tolist()==[100.,110.,99.]
    df.iloc[1,0]=0; df.to_pickle(path)
    with pytest.raises(ValueError,match='Invalid close'): export_cache(tmp_path,tmp_path/'bad.csv',[('crypto','BTC')])
