"""Macro news ingestion and macro agent configuration.

The ETF universe is the set of keys in ``etf_keywords``. Override the agent model at runtime
with the MACRO_AGENT_MODEL env var.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class AgentConfig(BaseModel):
    model: str = "openai:gpt-4o-mini"
    retries: int = Field(2, ge=0)


class WindowConfig(BaseModel):
    lookback_days: int = Field(14, gt=0)  # news window before the cutoff
    max_items: int = Field(25, gt=0)  # max news items shown to the agent
    summary_max_chars: int = Field(300, gt=0)


class RssSource(BaseModel):
    name: str
    url: str


class FredSeries(BaseModel):
    series_id: str
    label: str
    mode: Literal["release", "daily_digest"] = "release"
    etfs: list[str] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)


class NewsConfig(BaseModel):
    macro_agent: AgentConfig  # regime + per-ETF macro rating
    window: WindowConfig
    etf_keywords: dict[str, list[str]]
    etf_names: dict[str, str] = Field(default_factory=dict)  # ticker -> what the ETF holds, shown to the agent
    theme_keywords: dict[str, list[str]]
    rss_sources: list[RssSource]
    fred_series: list[FredSeries]
    theme_keywords: dict[str, list[str]]
    rss_sources: list[RssSource]

    @field_validator("etf_keywords", "theme_keywords")
    @classmethod
    def _lowercase_keywords(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        # Matching is done against lower-cased text
        return {k: [w.lower() for w in words] for k, words in v.items()}

    @field_validator("etf_keywords")
    @classmethod
    def _non_empty_universe(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        if not v:
            raise ValueError("etf_keywords must define at least one ETF")
        return v

    @model_validator(mode="after")
    def _names_match_universe(self) -> "NewsConfig":
        unknown = set(self.etf_names) - set(self.etf_keywords)
        if unknown:
            raise ValueError(f"etf_names has tickers outside the universe: {sorted(unknown)}")
        return self


NEWS_CONFIG = NewsConfig(
    macro_agent=AgentConfig(model="openai:gpt-4o", retries=2),
    window=WindowConfig(lookback_days=14, max_items=40, summary_max_chars=300),
    # Keywords matched against "title + summary"
    etf_keywords= {
        
    # --- Asset Class ETFs (Equities, Fixed Income, Commodities, Real Estate) ---
    "SPY": ["s&p 500", "large cap", "us equities", "stock market", "wall street", "earnings"],
    "IWM": ["russell 2000", "small cap", "small-cap", "domestic stocks", "regional banks"],
    "EFA": ["msci eafe", "developed markets", "european stocks", "japanese equities", "international developed"],
    "EEM": ["emerging markets", "china equities", "developing economies", "em currencies", "brics"],
    "AGG": ["aggregate bond", "investment grade", "fixed income", "bond market", "core bonds"],
    "TLT": ["20+ year treasury", "long-term treasury", "bond yield", "10-year", "30-year", "federal reserve", "fed", "rate"],
    "SHY": ["1-3 year treasury", "short-term treasury", "t-bill", "front-end rates", "cash equivalent", "money market"],
    "TIP": ["tips", "inflation-protected", "breakeven inflation", "cpi", "real yield"],
    "LQD": ["corporate bond", "investment-grade credit", "credit spread", "corporate debt"],
    "HYG": ["high yield", "junk bond", "high-yield credit", "default risk", "leveraged credit"],
    "GLD": ["gold", "bullion", "precious metals", "safe haven", "central bank gold"],
    "DBC": ["commodities", "commodity index", "crude oil", "copper", "agriculture", "raw materials"],
    "VNQ": ["reit", "real estate", "commercial property", "cap rate", "mortgage rate", "housing market"],

    # --- 11 Select Sector SPDR ETFs ---
    "XLK": ["technology", "semiconductor", "software", "cloud computing", "artificial intelligence", "ai", "big tech"],
    "XLF": ["financials", "banks", "banking", "net interest margin", "investment banking", "insurance", "credit"],
    "XLV": ["health care", "healthcare", "pharma", "pharmaceutical", "biotech", "medical devices", "medicare"],
    "XLE": ["energy", "oil", "crude", "opec", "natural gas", "refining", "drilling"],
    "XLI": ["industrials", "manufacturing", "aerospace", "defense", "supply chain", "freight", "infrastructure"],
    "XLY": ["consumer discretionary", "retail sales", "e-commerce", "automotive", "travel", "leisure", "consumer spending"],
    "XLP": ["consumer staples", "packaged food", "beverages", "household products", "grocery", "defensive retail"],
    "XLU": ["utilities", "electric power", "grid", "power demand", "regulated utility", "clean power"],
    "XLB": ["materials", "chemicals", "mining", "metals", "steel", "lithium", "industrial gases"],
    "XLRE": ["real estate sector", "reits", "data center reit", "industrial reit", "office vacancy"],
    "XLC": ["communication services", "telecom", "streaming", "digital advertising", "social media", "media"],

    # --- Investment Style & Factor ETFs ---
    "IWF": ["russell 1000 growth", "growth stocks", "large-cap growth", "high multiple", "mega-cap growth"],
    "IWD": ["russell 1000 value", "value stocks", "large-cap value", "cyclical value", "low valuation"],
    "MTUM": ["momentum", "momentum factor", "trend following", "relative strength", "price momentum"],
    "QUAL": ["quality factor", "high roe", "strong balance sheet", "earnings stability", "low leverage"],
    "USMV": ["minimum volatility", "low volatility", "defensive equities", "downside protection", "risk-off"],
    "SCHD": ["dividend", "dividend growth", "equity income", "high dividend yield", "cash flow yield"],

    # --- Crypto ETFs (One Representative per Asset Class) ---
    "IBIT": ["bitcoin", "btc", "spot bitcoin", "bitcoin etf", "crypto inflows"],          # Spot Bitcoin (iShares Bitcoin Trust ETF)
    "ETHA": ["ethereum", "ether", "eth", "spot ether", "smart contracts", "defi"],         # Spot Ethereum (iShares Ethereum Trust ETF)
    "BSOL": ["solana", "sol", "spot solana", "solana staking", "layer-1"],                 # Spot Solana (Bitwise Solana Staking ETF)
    "GDLC": ["crypto index", "multi-coin", "digital asset basket", "altcoins"],            # Multi-Coin Crypto Index (Grayscale Digital Large Cap Fund)
    "BLOK": ["blockchain", "crypto mining", "crypto equities", "coinbase"],    

    },
    # What each ETF holds, shown next to its ticker in the agent's prompt so it never has to guess
    # from the ticker (BSOL is a Solana fund, not solar). Changing a description triggers new LLM runs.
    etf_names={
        "SPY": "SPDR S&P 500 ETF Trust: US large-cap stocks",
        "IWM": "iShares Russell 2000 ETF: US small-cap stocks",
        "EFA": "iShares MSCI EAFE ETF: developed-market stocks outside the US and Canada",
        "EEM": "iShares MSCI Emerging Markets ETF: emerging-market stocks",
        "AGG": "iShares Core US Aggregate Bond ETF: broad US investment-grade bonds",
        "TLT": "iShares 20+ Year Treasury Bond ETF: long-maturity US Treasuries",
        "SHY": "iShares 1-3 Year Treasury Bond ETF: short-maturity US Treasuries",
        "TIP": "iShares TIPS Bond ETF: inflation-protected US Treasuries",
        "LQD": "iShares iBoxx $ Investment Grade Corporate Bond ETF: US investment-grade corporate bonds",
        "HYG": "iShares iBoxx $ High Yield Corporate Bond ETF: US high-yield (junk) corporate bonds",
        "GLD": "SPDR Gold Shares: physical gold",
        "DBC": "Invesco DB Commodity Index Tracking Fund: diversified commodity futures (energy, metals, agriculture)",
        "VNQ": "Vanguard Real Estate ETF: US REITs",
        "XLK": "Technology Select Sector SPDR: US technology stocks",
        "XLF": "Financial Select Sector SPDR: US banks, insurers and other financials",
        "XLV": "Health Care Select Sector SPDR: US health care stocks",
        "XLE": "Energy Select Sector SPDR: US oil and gas stocks",
        "XLI": "Industrial Select Sector SPDR: US industrial stocks (aerospace, machinery, transport)",
        "XLY": "Consumer Discretionary Select Sector SPDR: US retail, autos, leisure stocks",
        "XLP": "Consumer Staples Select Sector SPDR: US food, beverage, household product stocks",
        "XLU": "Utilities Select Sector SPDR: US electric, gas and water utility stocks",
        "XLB": "Materials Select Sector SPDR: US chemicals, mining and metals stocks",
        "XLRE": "Real Estate Select Sector SPDR: US real estate stocks (REITs)",
        "XLC": "Communication Services Select Sector SPDR: US telecom, media and internet platform stocks",
        "IWF": "iShares Russell 1000 Growth ETF: US large-cap growth stocks",
        "IWD": "iShares Russell 1000 Value ETF: US large-cap value stocks",
        "MTUM": "iShares MSCI USA Momentum Factor ETF: US stocks with strong recent price momentum",
        "QUAL": "iShares MSCI USA Quality Factor ETF: US stocks with high profitability and stable earnings",
        "USMV": "iShares MSCI USA Min Vol Factor ETF: low-volatility US stocks",
        "SCHD": "Schwab US Dividend Equity ETF: US stocks with high, sustainable dividends",
        "IBIT": "iShares Bitcoin Trust ETF: holds spot Bitcoin (a cryptocurrency)",
        "ETHA": "iShares Ethereum Trust ETF: holds spot Ether (a cryptocurrency)",
        "BSOL": "Bitwise Solana Staking ETF: holds spot Solana (SOL, a cryptocurrency); not a solar-energy fund",
        "GDLC": "Grayscale Digital Large Cap Fund: basket of the largest cryptocurrencies",
        "BLOK": "Amplify Transformational Data Sharing ETF: stocks of companies using blockchain technology",
    },
    theme_keywords={
        "monetary_policy": ["fed", "fomc", "interest rate", "rate cut", "rate hike", "monetary"],
        "inflation_growth": ["inflation", "cpi", "gdp", "growth", "unemployment", "jobs", "recession"],
        "commodities_energy": ["oil", "gold", "energy", "commodities"],
    },
    rss_sources=[
        RssSource(
            name="Fed_Monetary",
            url="https://www.federalreserve.gov/feeds/press_monetary.xml",
        ),
    ],
    # A series' `etfs` is only a hint shown to the macro agent (empty = general macro).
    # mode "release": one item per release, dated at first publication (monthly/weekly/quarterly
    # data). mode "daily_digest": one item per completed week for daily market series, which
    # have no vintage history on FRED.
    fred_series=[
        # Macro releases
        FredSeries(series_id="UNRATE", label="US Unemployment Rate", themes=["inflation_growth"]),
        FredSeries(series_id="PAYEMS", label="Nonfarm Payrolls", themes=["inflation_growth"]),
        FredSeries(series_id="CPIAUCSL", label="CPI All Items", themes=["inflation_growth"]),
        FredSeries(series_id="GDPC1", label="Real GDP", themes=["inflation_growth"]),
        FredSeries(series_id="FEDFUNDS", label="Effective Fed Funds Rate", themes=["monetary_policy"]),
        FredSeries(series_id="ICSA", label="Initial Jobless Claims", themes=["inflation_growth"]),
        # Rates and credit
        FredSeries(series_id="DGS2", label="2Y Treasury Yield", mode="daily_digest", etfs=["SHY", "AGG"], themes=["monetary_policy"]),
        FredSeries(series_id="DGS10", label="10Y Treasury Yield", mode="daily_digest", etfs=["TLT", "AGG", "VNQ", "XLU"], themes=["monetary_policy"]),
        FredSeries(series_id="DGS30", label="30Y Treasury Yield", mode="daily_digest", etfs=["TLT"], themes=["monetary_policy"]),
        FredSeries(series_id="T10Y2Y", label="10Y-2Y Yield Curve Spread", mode="daily_digest", etfs=["XLF", "IWM"], themes=["monetary_policy"]),
        FredSeries(series_id="T10YIE", label="10Y Breakeven Inflation", mode="daily_digest", etfs=["TIP"], themes=["inflation_growth"]),
        FredSeries(series_id="DFII10", label="10Y Real Yield (TIPS)", mode="daily_digest", etfs=["TIP", "GLD"], themes=["monetary_policy"]),
        FredSeries(series_id="BAMLC0A0CM", label="US IG Credit Spread (OAS)", mode="daily_digest", etfs=["LQD"]),
        FredSeries(series_id="BAMLH0A0HYM2", label="US High Yield Credit Spread (OAS)", mode="daily_digest", etfs=["HYG"]),
        # Commodities, FX, volatility, equities
        FredSeries(series_id="DCOILWTICO", label="WTI Crude Oil Price", mode="daily_digest", etfs=["XLE", "DBC"], themes=["commodities_energy"]),
        FredSeries(series_id="DTWEXBGS", label="Broad US Dollar Index", mode="daily_digest", etfs=["EEM", "EFA", "GLD", "DBC"]),
        FredSeries(series_id="VIXCLS", label="CBOE VIX", mode="daily_digest", etfs=["USMV"]),
        FredSeries(series_id="SP500", label="S&P 500 Index", mode="daily_digest", etfs=["SPY"]),
        # Crypto
        FredSeries(series_id="CBBTCUSD", label="Bitcoin Price (Coinbase)", mode="daily_digest", etfs=["IBIT", "BLOK"]),
        FredSeries(series_id="CBETHUSD", label="Ethereum Price (Coinbase)", mode="daily_digest", etfs=["ETHA"]),
        # Sector and real-economy releases
        FredSeries(series_id="MORTGAGE30US", label="30Y Mortgage Rate", etfs=["VNQ", "XLRE"]),
        FredSeries(series_id="HOUST", label="Housing Starts", etfs=["VNQ", "XLRE"]),
        FredSeries(series_id="RSXFS", label="Retail Sales ex Food Services", etfs=["XLY", "XLP"]),
        FredSeries(series_id="UMCSENT", label="UMich Consumer Sentiment", etfs=["XLY"]),
        FredSeries(series_id="INDPRO", label="Industrial Production", etfs=["XLI", "XLB"]),
        FredSeries(series_id="PPIACO", label="PPI All Commodities", etfs=["XLB", "DBC"], themes=["inflation_growth"]),
        FredSeries(series_id="CPIUFDSL", label="CPI Food", etfs=["XLP"], themes=["inflation_growth"]),
        FredSeries(series_id="CPIMEDSL", label="CPI Medical Care", etfs=["XLV"], themes=["inflation_growth"]),
        FredSeries(series_id="DRTSCILM", label="Bank Tightening Standards C&I Loans", etfs=["XLF"]),
    ],
)
