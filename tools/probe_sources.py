"""Probe free sources for neighbour prices, cross-border flows, TTF gas and EU CO2 (runs in Actions)."""
import json
import requests

H = {"User-Agent": "Mozilla/5.0 (research script)"}


def show(name, url, params=None, n=400):
    try:
        r = requests.get(url, params=params, headers=H, timeout=60)
        body = r.text[:n].replace("\n", " ")
        print(f"### {name}: HTTP {r.status_code}, {len(r.content)} bytes\n    {body}\n", flush=True)
        return r
    except Exception as e:  # noqa: BLE001
        print(f"### {name}: ERROR {e}\n", flush=True)


r = show("energy-charts openapi", "https://api.energy-charts.info/openapi.json", n=200)
if r is not None and r.ok:
    spec = r.json()
    for p, v in spec.get("paths", {}).items():
        params = [q.get("name") for op in v.values() for q in op.get("parameters", [])]
        print(f"    path {p} params {params}")
        if p in ("/price", "/cbpf", "/cbet"):
            for op in v.values():
                for q in op.get("parameters", []):
                    print("       ", json.dumps(q)[:1500])
for bzn in ["FR", "NL", "AT", "PL", "CH", "DK1", "DK2", "SE4", "NO2", "BE", "CZ", "IT-North"]:
    show(f"EC price {bzn} 2016", "https://api.energy-charts.info/price",
         {"bzn": bzn, "start": "2016-03-01", "end": "2016-03-02"}, n=150)
show("EC cbpf de 2016", "https://api.energy-charts.info/cbpf", {"country": "de", "start": "2016-03-01", "end": "2016-03-02"}, n=600)
show("EC cbet de 2016", "https://api.energy-charts.info/cbet", {"country": "de", "start": "2016-03-01", "end": "2016-03-02"}, n=600)
show("EC cbpf de 2026", "https://api.energy-charts.info/cbpf", {"country": "de", "start": "2026-11-20", "end": "2026-11-21"}, n=600)
for q in ["TTF", "Dutch TTF", "EUA", "carbon emissions", "EU carbon"]:
    show(f"yahoo search {q}", "https://query2.finance.yahoo.com/v1/finance/search", {"q": q, "quotesCount": 10}, n=1500)
for sym in ["TTF=F", "CO2.L", "EUA=F", "KRBN", "ECF=F", "MTF=F"]:
    show(f"yahoo chart {sym}", f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
         {"period1": 1420070400, "period2": 1800000000, "interval": "1d"}, n=300)
show("stooq ttf", "https://stooq.com/q/d/l/", {"s": "ttf.f", "i": "d"})
show("ICAP prices", "https://icapcarbonaction.com/en/ets-prices")
show("Ember carbon", "https://ember-energy.org/data/carbon-price-viewer/")
show("Ember api", "https://api.ember-energy.org/v1/")
show("sandbag", "https://sandbag.be/carbon-price-viewer/")
show("investing ttf", "https://www.investing.com/commodities/dutch-ttf-gas-c1-futures-historical-data", n=100)
show("eex", "https://www.eex.com/en/market-data/environmentals/eu-ets-auctions", n=100)
show("SMARD FR price 4170?", "https://www.smard.de/app/chart_data/4170/DE-LU/index_hour.json", n=150)
show("datahub ttf", "https://datahub.io/core/natural-gas", n=200)
show("fred PNGASEU", "https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": "PNGASEUUSDM"}, n=200)
