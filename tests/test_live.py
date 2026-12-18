import io
import json
import urllib.request

import polars as pl

from trapdoor.forecast import live


def test_one_request_and_implied_loss_from_the_quote(monkeypatch):
    seen = []

    def fake(req, timeout):
        seen.append(req.full_url)
        return io.BytesIO(json.dumps([{"ticker": "aaa", "tngoLast": 8.0, "timestamp": "t"}, {"ticker": "bbb", "tngoLast": None, "timestamp": "t"}]).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    q = live.quotes(["AAA", "BBB"], "k")
    assert seen == [live.URL + "AAA,BBB"] and q["ticker"].to_list() == ["AAA"]
    funds = pl.DataFrame({"cik": [1, 2], "ticker": ["AAA", "BBB"], "navps": [10.0, 10.0], "nav": [100.0, 100.0], "investments": [200.0, 200.0]})
    forecast = pl.DataFrame({"cik": [1], "forecast_loss": [0.01], "thin": [False]})
    t = live.table(funds, forecast, q)
    assert t["ticker"].to_list() == ["AAA"]
    assert round(t["implied_loss"][0], 6) == 0.1   # 20% discount over 2x assets per NAV
