"""Stock universe: liquid NSE/BSE names (roughly Nifty 100 plus popular mid-caps).

Each entry is the NSE symbol, the company name and a sector. Yahoo Finance
tickers are the symbol plus ".NS" (NSE) or ".BO" (BSE). Symbols that Yahoo
does not recognise are skipped at download time, so stale codes do no harm.
"""
from __future__ import annotations

UNIVERSE: list[tuple[str, str, str]] = [
    ("RELIANCE", "Reliance Industries", "Energy"),
    ("TCS", "Tata Consultancy Services", "IT"),
    ("HDFCBANK", "HDFC Bank", "Banks"),
    ("ICICIBANK", "ICICI Bank", "Banks"),
    ("INFY", "Infosys", "IT"),
    ("BHARTIARTL", "Bharti Airtel", "Telecom"),
    ("ITC", "ITC", "FMCG"),
    ("SBIN", "State Bank of India", "Banks"),
    ("LT", "Larsen & Toubro", "Infrastructure"),
    ("HINDUNILVR", "Hindustan Unilever", "FMCG"),
    ("KOTAKBANK", "Kotak Mahindra Bank", "Banks"),
    ("AXISBANK", "Axis Bank", "Banks"),
    ("BAJFINANCE", "Bajaj Finance", "Financials"),
    ("BAJAJFINSV", "Bajaj Finserv", "Financials"),
    ("HCLTECH", "HCL Technologies", "IT"),
    ("WIPRO", "Wipro", "IT"),
    ("TECHM", "Tech Mahindra", "IT"),
    ("LTIM", "LTIMindtree", "IT"),
    ("MARUTI", "Maruti Suzuki", "Auto"),
    ("M&M", "Mahindra & Mahindra", "Auto"),
    ("TMPV", "Tata Motors Passenger Vehicles", "Auto"),
    ("BAJAJ-AUTO", "Bajaj Auto", "Auto"),
    ("HEROMOTOCO", "Hero MotoCorp", "Auto"),
    ("EICHERMOT", "Eicher Motors", "Auto"),
    ("TVSMOTOR", "TVS Motor", "Auto"),
    ("SUNPHARMA", "Sun Pharmaceutical", "Pharma"),
    ("DRREDDY", "Dr. Reddy's Laboratories", "Pharma"),
    ("CIPLA", "Cipla", "Pharma"),
    ("DIVISLAB", "Divi's Laboratories", "Pharma"),
    ("APOLLOHOSP", "Apollo Hospitals", "Healthcare"),
    ("ASIANPAINT", "Asian Paints", "Consumer"),
    ("TITAN", "Titan Company", "Consumer"),
    ("NESTLEIND", "Nestle India", "FMCG"),
    ("BRITANNIA", "Britannia Industries", "FMCG"),
    ("TATACONSUM", "Tata Consumer Products", "FMCG"),
    ("DABUR", "Dabur India", "FMCG"),
    ("GODREJCP", "Godrej Consumer Products", "FMCG"),
    ("ULTRACEMCO", "UltraTech Cement", "Cement"),
    ("GRASIM", "Grasim Industries", "Cement"),
    ("SHREECEM", "Shree Cement", "Cement"),
    ("AMBUJACEM", "Ambuja Cements", "Cement"),
    ("NTPC", "NTPC", "Power"),
    ("POWERGRID", "Power Grid Corporation", "Power"),
    ("TATAPOWER", "Tata Power", "Power"),
    ("ADANIPOWER", "Adani Power", "Power"),
    ("ADANIGREEN", "Adani Green Energy", "Power"),
    ("ADANIENT", "Adani Enterprises", "Conglomerate"),
    ("ADANIPORTS", "Adani Ports & SEZ", "Infrastructure"),
    ("ONGC", "Oil & Natural Gas Corp", "Energy"),
    ("BPCL", "Bharat Petroleum", "Energy"),
    ("IOC", "Indian Oil Corporation", "Energy"),
    ("GAIL", "GAIL (India)", "Energy"),
    ("COALINDIA", "Coal India", "Metals & Mining"),
    ("TATASTEEL", "Tata Steel", "Metals & Mining"),
    ("JSWSTEEL", "JSW Steel", "Metals & Mining"),
    ("HINDALCO", "Hindalco Industries", "Metals & Mining"),
    ("VEDL", "Vedanta", "Metals & Mining"),
    ("NMDC", "NMDC", "Metals & Mining"),
    ("SBILIFE", "SBI Life Insurance", "Insurance"),
    ("HDFCLIFE", "HDFC Life Insurance", "Insurance"),
    ("ICICIPRULI", "ICICI Prudential Life", "Insurance"),
    ("INDUSINDBK", "IndusInd Bank", "Banks"),
    ("BANKBARODA", "Bank of Baroda", "Banks"),
    ("PNB", "Punjab National Bank", "Banks"),
    ("CANBK", "Canara Bank", "Banks"),
    ("FEDERALBNK", "Federal Bank", "Banks"),
    ("IDFCFIRSTB", "IDFC First Bank", "Banks"),
    ("SHRIRAMFIN", "Shriram Finance", "Financials"),
    ("CHOLAFIN", "Cholamandalam Investment", "Financials"),
    ("PFC", "Power Finance Corporation", "Financials"),
    ("RECLTD", "REC", "Financials"),
    ("JIOFIN", "Jio Financial Services", "Financials"),
    ("ETERNAL", "Eternal (Zomato)", "Consumer Tech"),
    ("NYKAA", "FSN E-Commerce (Nykaa)", "Consumer Tech"),
    ("PAYTM", "One 97 Communications (Paytm)", "Consumer Tech"),
    ("NAUKRI", "Info Edge", "Consumer Tech"),
    ("TRENT", "Trent", "Retail"),
    ("DMART", "Avenue Supermarts", "Retail"),
    ("HAL", "Hindustan Aeronautics", "Defence"),
    ("BEL", "Bharat Electronics", "Defence"),
    ("BHEL", "Bharat Heavy Electricals", "Capital Goods"),
    ("SIEMENS", "Siemens", "Capital Goods"),
    ("ABB", "ABB India", "Capital Goods"),
    ("CGPOWER", "CG Power", "Capital Goods"),
    ("POLYCAB", "Polycab India", "Capital Goods"),
    ("HAVELLS", "Havells India", "Consumer Durables"),
    ("DIXON", "Dixon Technologies", "Consumer Durables"),
    ("PIDILITIND", "Pidilite Industries", "Chemicals"),
    ("SRF", "SRF", "Chemicals"),
    ("DLF", "DLF", "Real Estate"),
    ("GODREJPROP", "Godrej Properties", "Real Estate"),
    ("LODHA", "Macrotech Developers", "Real Estate"),
    ("INDIGO", "InterGlobe Aviation", "Aviation"),
    ("IRCTC", "IRCTC", "Travel"),
    ("INDHOTEL", "Indian Hotels", "Travel"),
    ("IRFC", "Indian Railway Finance Corp", "Financials"),
    ("RVNL", "Rail Vikas Nigam", "Infrastructure"),
    ("MAZDOCK", "Mazagon Dock Shipbuilders", "Defence"),
    ("SUZLON", "Suzlon Energy", "Power"),
    ("PERSISTENT", "Persistent Systems", "IT"),
    ("COFORGE", "Coforge", "IT"),
    ("MPHASIS", "Mphasis", "IT"),
    ("LUPIN", "Lupin", "Pharma"),
    ("AUROPHARMA", "Aurobindo Pharma", "Pharma"),
    ("MAXHEALTH", "Max Healthcare", "Healthcare"),
    ("MOTHERSON", "Samvardhana Motherson", "Auto"),
    ("BOSCHLTD", "Bosch", "Auto"),
    ("ASHOKLEY", "Ashok Leyland", "Auto"),
    ("VBL", "Varun Beverages", "FMCG"),
    ("UNITDSPR", "United Spirits", "FMCG"),
]

INDEX_TICKERS = {"NSE": "^NSEI", "BSE": "^BSESN"}  # Nifty 50, Sensex
EXCHANGE_SUFFIX = {"NSE": ".NS", "BSE": ".BO"}


def yahoo_ticker(symbol: str, exchange: str = "NSE") -> str:
    return f"{symbol}{EXCHANGE_SUFFIX[exchange]}"


def symbol_from_ticker(ticker: str) -> str:
    for sfx in EXCHANGE_SUFFIX.values():
        if ticker.endswith(sfx):
            return ticker[: -len(sfx)]
    return ticker


NAMES = {s: n for s, n, _ in UNIVERSE}
SECTORS = {s: sec for s, _, sec in UNIVERSE}
