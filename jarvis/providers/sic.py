"""SIC codes to tradeable sectors.

`config/risk_policy.yaml` has carried `max_sector_pct: 0.35` since the first
commit with no sector data behind it, so the limit has never been enforceable.
Tiingo does not entitle sector membership on this plan -- the field exists and
its value is the literal string "Field not available for free/evaluation". SEC
EDGAR's `submissions` endpoint carries `sic` and `sicDescription` per filer, for
free, and pairs with the CIK map already cached.

Two things about this mapping that matter more than its details.

**SIC is a 1930s taxonomy and it shows.** It has no "Technology" division:
software sits under Services, semiconductors under Manufacturing, and internet
retail under Retail Trade next to department stores. A naive division-level
mapping would put NVDA and a furniture factory in the same bucket, which would
make a sector concentration limit worse than none -- it would permit exactly the
concentration it exists to prevent. So the mapping is by four-digit range, not
by division, and the ranges are chosen for how the names actually co-move.

**A missing sector is UNKNOWN, never a guess.** An exposure limit that silently
pools everything it cannot classify into one bucket either blocks everything or
blocks nothing. `sector_for` returns UNKNOWN and the caller decides; the risk
manager treats UNKNOWN conservatively rather than ignoring it.
"""

from __future__ import annotations

__all__ = ["SECTORS", "SIC_RANGES", "sector_for"]

SECTOR_UNKNOWN = "UNKNOWN"

# Ordered most-specific first. The first range containing the code wins, so a
# narrow technology range placed before the broad manufacturing range is what
# stops semiconductors being filed as machinery.
SIC_RANGES: tuple[tuple[int, int, str], ...] = (
    # -- Technology ---------------------------------------------------------
    (3570, 3579, "Technology"),        # computer & office equipment
    (3600, 3609, "Technology"),        # electronic & electrical equipment
    (3612, 3629, "Technology"),
    (3660, 3669, "Communication Services"),  # comms equipment
    (3670, 3679, "Technology"),        # semiconductors & components
    (3680, 3689, "Technology"),
    (3690, 3699, "Technology"),
    (7370, 7379, "Technology"),        # software & data processing
    (7389, 7389, "Technology"),
    # -- Healthcare ---------------------------------------------------------
    (2833, 2836, "Healthcare"),        # pharma & biologics
    (3826, 3829, "Healthcare"),
    (3841, 3851, "Healthcare"),        # medical devices
    (5047, 5047, "Healthcare"),
    (5122, 5122, "Healthcare"),
    (5912, 5912, "Healthcare"),        # drug stores
    (8000, 8099, "Healthcare"),        # health services
    (8731, 8734, "Healthcare"),        # commercial research
    # -- Energy -------------------------------------------------------------
    (1200, 1299, "Energy"),            # coal
    (1300, 1399, "Energy"),            # oil & gas extraction
    (1381, 1389, "Energy"),
    (2911, 2911, "Energy"),            # petroleum refining
    (4922, 4925, "Energy"),            # natural gas transmission
    (5171, 5172, "Energy"),
    # -- Materials ----------------------------------------------------------
    (1000, 1119, "Materials"),         # metal mining
    (1400, 1499, "Materials"),
    (2600, 2699, "Materials"),         # paper
    (2800, 2824, "Materials"),         # chemicals
    (2840, 2899, "Materials"),
    (3200, 3299, "Materials"),         # stone, clay, glass
    (3300, 3399, "Materials"),         # primary metals
    # -- Industrials --------------------------------------------------------
    (1500, 1799, "Industrials"),       # construction
    (3400, 3499, "Industrials"),       # fabricated metal
    (3500, 3569, "Industrials"),       # industrial machinery
    (3580, 3599, "Industrials"),
    (3700, 3716, "Industrials"),       # motor vehicles
    (3720, 3799, "Industrials"),       # aerospace & defence
    (3800, 3825, "Industrials"),
    (4000, 4213, "Industrials"),       # rail & trucking
    (4400, 4499, "Industrials"),
    (4500, 4599, "Industrials"),       # air transport
    (4700, 4799, "Industrials"),
    (8711, 8713, "Industrials"),
    # -- Consumer Discretionary ---------------------------------------------
    (2200, 2399, "Consumer Discretionary"),  # textiles & apparel
    (2500, 2599, "Consumer Discretionary"),
    (3020, 3199, "Consumer Discretionary"),
    (3630, 3659, "Consumer Discretionary"),  # household appliances
    (3717, 3719, "Consumer Discretionary"),
    (3900, 3999, "Consumer Discretionary"),
    (5200, 5399, "Consumer Discretionary"),
    (5500, 5899, "Consumer Discretionary"),  # incl. 58xx restaurants
    (5900, 5911, "Consumer Discretionary"),
    (5913, 5999, "Consumer Discretionary"),
    (7000, 7099, "Consumer Discretionary"),  # hotels
    # 7900-7999 only: amusement and recreation. 7812-7841 is motion-picture
    # production and belongs to Communication Services, and a range starting at
    # 7800 would shadow it -- first match wins, so the broader range must not
    # come first.
    (7900, 7999, "Consumer Discretionary"),  # amusement & recreation
    (8200, 8299, "Consumer Discretionary"),
    # -- Consumer Staples ---------------------------------------------------
    (100, 999, "Consumer Staples"),    # agriculture
    (2000, 2199, "Consumer Staples"),  # food & tobacco
    (2400, 2499, "Consumer Staples"),
    (2825, 2832, "Consumer Staples"),
    (5140, 5149, "Consumer Staples"),
    (5400, 5499, "Consumer Staples"),  # grocery
    # -- Financials ---------------------------------------------------------
    (6000, 6199, "Financials"),        # banks
    (6200, 6299, "Financials"),        # brokers & exchanges
    (6300, 6411, "Financials"),        # insurance
    (6700, 6769, "Financials"),
    # 6770 "Blank Checks" is deliberately absent: a SPAC is a pool of cash
    # looking for a target, not a financial company, and bucketing it with
    # banks would let a sector limit pass concentration it should catch.
    (6199, 6199, "Financials"),
    # -- Real Estate --------------------------------------------------------
    (6500, 6599, "Real Estate"),
    (6798, 6799, "Real Estate"),       # REITs
    # -- Communication Services ---------------------------------------------
    (2700, 2799, "Communication Services"),  # publishing
    (4800, 4899, "Communication Services"),  # telecom & broadcasting
    (7310, 7319, "Communication Services"),
    (7812, 7841, "Communication Services"),
    # -- Utilities ----------------------------------------------------------
    (4900, 4921, "Utilities"),
    (4930, 4999, "Utilities"),
)

SECTORS: tuple[str, ...] = (
    "Technology",
    "Healthcare",
    "Financials",
    "Consumer Discretionary",
    "Consumer Staples",
    "Industrials",
    "Energy",
    "Materials",
    "Utilities",
    "Real Estate",
    "Communication Services",
)


def sector_for(sic: str | int | None) -> str:
    """The sector a SIC code belongs to, or UNKNOWN.

    Never guesses. A code outside every range -- blank-cheque vehicles at 6770,
    unclassified filers, foreign private issuers with no SIC -- comes back
    UNKNOWN so the caller can treat it conservatively rather than have it
    silently pooled with something it does not resemble.
    """
    if sic is None:
        return SECTOR_UNKNOWN
    try:
        code = int(str(sic).strip().lstrip("0") or 0)
    except (TypeError, ValueError):
        return SECTOR_UNKNOWN
    if code <= 0:
        return SECTOR_UNKNOWN
    for low, high, sector in SIC_RANGES:
        if low <= code <= high:
            return sector
    return SECTOR_UNKNOWN
