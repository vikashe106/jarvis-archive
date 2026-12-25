"""
Biotech pipeline lens — the DORADO paper applied to a listed drug company.

Only for archetypes `clinical_biotech` and `pharma` (see business_profile).
Built from free, citable inputs only:
  * the company's ACTIVE interventional trials, ClinicalTrials.gov API v2;
  * phase -> approval probability (BIO / Informa / QLS, "Clinical Development
    Success Rates 2011-2020", all indications):
        P1 -> approval  7.9%   P2 -> approval 15.1%   P3 -> approval 52.4%
    (from the published transition rates 52.0% / 28.9% / 57.8% / 90.6%);
  * outcome correlation from the DORADO paper's empirical example (Siah et al.
    2021b, glioblastoma portfolio): 0.41 within a therapeutic area, 0.10 across.
All three are DECLARED ASSUMPTIONS and the report prints them every time.

What it reports, and why each piece matters:
  * expected approvals = sum of phase PoS (correlation does not change this);
  * P(at least one approval) independent vs correlated: correlation makes a
    pipeline LESS diversified than its program count suggests;
  * "effective independent shots": how many uncorrelated programs would give
    the same P(>=1) — the honest size of the pipeline;
  * lead-readout contagion (the paper's information value): how the rest of
    the pipeline's expected approvals move when the most advanced program
    succeeds or fails. A readout reprices the whole company, not one drug;
  * market yardstick: enterprise value per expected approval (a reverse-DCF
    style "what is the market paying", NOT a valuation);
  * cash runway at the trailing free-cash-flow burn.

It never invents per-drug sales, never sizes a position, never adopts a signal.
Program extraction from trial records is heuristic (one investigational
intervention per trial, normalised by company code) and says so.
"""

from __future__ import annotations

import json
import math
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

CT_URL = "https://clinicaltrials.gov/api/v2/studies"
ACTIVE = "RECRUITING,ACTIVE_NOT_RECRUITING,NOT_YET_RECRUITING,ENROLLING_BY_INVITATION"
CT_FIELDS = ",".join([
    "protocolSection.identificationModule.nctId",
    "protocolSection.sponsorCollaboratorsModule.leadSponsor",
    "protocolSection.designModule",
    "protocolSection.armsInterventionsModule.interventions",
    "protocolSection.conditionsModule.conditions",
    "derivedSection.conditionBrowseModule",
])
MAX_PAGES = 5                       # 500 trials; big pharma is truncated, and says so

# declared assumptions --------------------------------------------------------
PHASE_POS = {1: 0.079, 2: 0.151, 3: 0.524}
PHASE_POS_SOURCE = ("BIO/Informa/QLS 2021, all indications "
                    "(P1 7.9%, P2 15.1%, P3 52.4% to approval)")
RHO_WITHIN = 0.41
RHO_ACROSS = 0.10
RHO_SOURCE = "DORADO paper / Siah et al. 2021b (0.41 within area, 0.10 across)"

# ClinicalTrials.gov lead-sponsor names that differ from the listed name
SPONSOR_ALIASES = {
    "MRNA": ["ModernaTX"],
    "LLY": ["Eli Lilly and Company"],
    "JNJ": ["Janssen Research & Development", "Johnson & Johnson"],
    "MRK": ["Merck Sharp & Dohme"],
    "GILD": ["Gilead Sciences"],
    "BMY": ["Bristol-Myers Squibb"],
    "ABBV": ["AbbVie"],
    "AMGN": ["Amgen"],
    "REGN": ["Regeneron Pharmaceuticals"],
    "BIIB": ["Biogen"],
    "AZN": ["AstraZeneca"],
    "NVS": ["Novartis Pharmaceuticals", "Novartis"],
}

_SUFFIX = re.compile(r"[,\s]+(inc\.?|incorporated|corporation|corp\.?|plc|ag|n\.?v\.?|"
                     r"s\.?a\.?|ltd\.?|limited|co\.?|company|holdings?|group|se|a/s|"
                     r"and company|& co\.?)$", re.I)
_CODE = re.compile(r"\b([A-Za-z]{1,6}-?\d{2,6}[A-Za-z]?)\b")
_NOT_CODES = {"COVID19", "SARSCOV2", "H1N1", "H5N1", "IL2", "IL6", "IL17", "IL23",
              "PD1", "CD19", "CD20", "CD22", "CD30", "CD33", "CD38", "CD123"}
_SKIP_INTERVENTION = re.compile(r"placebo|standard of care|saline|vehicle|"
                                r"best supportive|observation|usual care", re.I)
_INVESTIGATIONAL = {"DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT"}

# MeSH tree term -> therapeutic-area block, first match wins
AREA_RULES = [
    ("oncology", ("Neoplasms",)),
    ("infectious", ("Infections", "Virus Diseases", "Bacterial Infections and Mycoses",
                    "Parasitic Diseases", "Communicable Diseases")),
    ("hematology", ("Hemic and Lymphatic Diseases",)),
    ("neuro_muscular", ("Nervous System Diseases", "Mental Disorders",
                        "Musculoskeletal Diseases")),
    ("cardiovascular", ("Cardiovascular Diseases",)),
    ("metabolic", ("Nutritional and Metabolic Diseases", "Endocrine System Diseases")),
    ("immunology", ("Immune System Diseases", "Skin and Connective Tissue Diseases",
                    "Respiratory Tract Diseases", "Digestive System Diseases")),
    ("rare_genetic", ("Genetic Diseases, Inborn",
                      "Congenital, Hereditary, and Neonatal Diseases and Abnormalities")),
]


@dataclass
class Program:
    pid: str                       # normalised key
    label: str                     # as written in the trial record
    phase: int                     # 1..3, most advanced active trial
    area: str
    n_trials: int = 1
    pos: float = 0.0


@dataclass
class PipelineResult:
    sponsor: str | None
    n_trials: int
    programs: list = field(default_factory=list)
    truncated: bool = False
    expected_approvals: float = 0.0
    p_any_independent: float = 0.0
    p_any_correlated: float = 0.0
    effective_shots: float | None = None
    lead: Program | None = None
    lead_success_rest: float | None = None      # E[approvals of the rest | lead ok]
    lead_failure_rest: float | None = None
    lead_area_pos_after_fail: float | None = None   # avg PoS, same area, after fail
    lead_area_pos_before: float | None = None
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# ClinicalTrials.gov (network edge)
# --------------------------------------------------------------------------- #
def _http_json(params: dict) -> dict:
    url = CT_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "jarvis-research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def core_name(name: str | None) -> str | None:
    if not name:
        return None
    prev, s = None, name.strip()
    while prev != s:
        prev, s = s, _SUFFIX.sub("", s).strip()
    return s or None


def sponsor_candidates(ticker: str, long_name: str | None) -> list[str]:
    out = list(SPONSOR_ALIASES.get(ticker.upper(), []))
    c = core_name(long_name)
    if c and c not in out:
        out.append(c)
    return out


def fetch_trials(candidates: list[str], http=_http_json) -> tuple[str | None, list, bool]:
    """First candidate whose lead-sponsor search returns matching INDUSTRY trials.
    Returns (matched sponsor name, studies, truncated)."""
    for cand in candidates:
        studies, token, pages = [], None, 0
        while pages < MAX_PAGES:
            params = {"query.lead": cand, "filter.overallStatus": ACTIVE,
                      "pageSize": 100, "fields": CT_FIELDS}
            if token:
                params["pageToken"] = token
            d = http(params)
            studies += d.get("studies", [])
            token, pages = d.get("nextPageToken"), pages + 1
            if not token:
                break
        key = _norm(cand)
        own = [s for s in studies if _lead_matches(s, key)]
        if own:
            name = Counter(_lead(s)["name"] for s in own).most_common(1)[0][0]
            return name, own, bool(token)
    return None, [], False


def _lead(s: dict) -> dict:
    return s.get("protocolSection", {}).get("sponsorCollaboratorsModule", {}) \
            .get("leadSponsor", {}) or {}


def _lead_matches(s: dict, key: str) -> bool:
    lead = _lead(s)
    n = _norm(lead.get("name"))
    return lead.get("class") == "INDUSTRY" and bool(key) and (
        n.startswith(key) or key.startswith(n))


# --------------------------------------------------------------------------- #
# trials -> programs (pure)
# --------------------------------------------------------------------------- #
def _phase(design: dict) -> int | None:
    if (design or {}).get("studyType") != "INTERVENTIONAL":
        return None
    ph = {"EARLY_PHASE1": 1, "PHASE1": 1, "PHASE2": 2, "PHASE3": 3}
    vals = [ph[p] for p in (design.get("phases") or []) if p in ph]
    return min(vals) if vals else None          # P1/P2 counts as P1: conservative


def _area(study: dict) -> str:
    cb = study.get("derivedSection", {}).get("conditionBrowseModule", {}) or {}
    terms = {m.get("term") for m in (cb.get("meshes") or []) + (cb.get("ancestors") or [])}
    for area, keys in AREA_RULES:
        if any(k in terms for k in keys):
            return area
    return "other"


def _codes(text: str) -> list[str]:
    out = []
    for m in _CODE.findall(text or ""):
        k = _norm(m).upper()
        if k not in _NOT_CODES and not k.isdigit():
            out.append((k, m))
    return out


def build_programs(studies: list) -> list[Program]:
    """One investigational intervention per trial, keyed by company code when the
    sponsor uses codes (BEAM-101, mRNA-1010, SRP-9003), else by name."""
    rows = []
    prefix_count = Counter()
    for s in studies:
        p = s.get("protocolSection", {})
        phase = _phase(p.get("designModule"))
        if phase is None:
            continue
        ivs = [i for i in (p.get("armsInterventionsModule", {}).get("interventions") or [])
               if i.get("type") in _INVESTIGATIONAL
               and not _SKIP_INTERVENTION.search(i.get("name") or "")]
        if not ivs:
            continue
        codes = [c for i in ivs for c in _codes(i.get("name", ""))]
        for k, _ in codes:
            prefix_count[re.match(r"[A-Z]+", k).group(0)] += 1
        rows.append((phase, _area(s), ivs, codes))

    own_prefixes = {px for px, n in prefix_count.items() if n >= 2}
    progs: dict[str, Program] = {}
    areas: dict[str, Counter] = defaultdict(Counter)
    for phase, area, ivs, codes in rows:
        mine = [c for c in codes if re.match(r"[A-Z]+", c[0]).group(0) in own_prefixes]
        if mine:
            key, label = mine[0]
        else:
            label = ivs[0].get("name", "").strip()
            key = _norm(label).upper()
        if not key:
            continue
        areas[key][area] += 1
        if key in progs:
            progs[key].phase = max(progs[key].phase, phase)
            progs[key].n_trials += 1
        else:
            progs[key] = Program(key, label, phase, area)
    for key, prog in progs.items():
        prog.area = areas[key].most_common(1)[0][0]
        prog.pos = PHASE_POS[prog.phase]
    return sorted(progs.values(), key=lambda x: (-x.phase, -x.n_trials, x.pid))


# --------------------------------------------------------------------------- #
# correlated-outcome math (pure) — the paper's Gaussian copula
# --------------------------------------------------------------------------- #
_X = np.linspace(-7.0, 7.0, 241)
_W = norm.pdf(_X) * (_X[1] - _X[0])


def _q(p: float, rho_w: float, rho_a: float) -> np.ndarray:
    """P(success | G, F) on the (G, F) grid."""
    a, b, c = math.sqrt(rho_a), math.sqrt(rho_w - rho_a), math.sqrt(1 - rho_w)
    t = norm.ppf(1 - p)
    return norm.cdf((a * _X[:, None] + b * _X[None, :] - t) / c)


def pipeline_math(programs: list[Program], rho_w: float = RHO_WITHIN,
                  rho_a: float = RHO_ACROSS) -> PipelineResult:
    if not 0 <= rho_a <= rho_w < 1:
        raise ValueError("need 0 <= rho_across <= rho_within < 1")
    r = PipelineResult(sponsor=None, n_trials=0, programs=programs)
    if not programs:
        return r
    ps = np.array([p.pos for p in programs])
    r.expected_approvals = float(ps.sum())
    r.p_any_independent = float(1 - np.prod(1 - ps))

    by_area: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(programs):
        by_area[p.area].append(i)
    log_none_G = np.zeros_like(_X)                  # log P(no approval | G)
    for idx in by_area.values():
        none_GF = np.ones((_X.size, _X.size))
        for i in idx:
            none_GF *= 1 - _q(programs[i].pos, rho_w, rho_a)
        log_none_G += np.log(np.clip(none_GF @ _W, 1e-300, None))
    r.p_any_correlated = float(1 - (_W * np.exp(log_none_G)).sum())

    pbar = float(ps.mean())
    if 0 < r.p_any_correlated < 0.999 and 0 < pbar < 1:     # undefined near certainty
        r.effective_shots = math.log(1 - r.p_any_correlated) / math.log(1 - pbar)

    # lead readout contagion
    li = 0                                          # sorted: most advanced first
    lead = programs[li]
    r.lead = lead
    q_lead = _q(lead.pos, rho_w, rho_a)
    p_lead = float(_W @ q_lead @ _W)
    lead_F_marg = q_lead @ _W                       # (G,) = int phi(F) q_lead dF
    joint_rest = 0.0
    same_area_joint, same_area_p = [], []
    for i, p in enumerate(programs):
        if i == li:
            continue
        qi = _q(p.pos, rho_w, rho_a)
        if p.area == lead.area:
            j = float(_W @ (qi * q_lead) @ _W)
            same_area_joint.append(j)
            same_area_p.append(p.pos)
        else:
            j = float(_W @ (lead_F_marg * (qi @ _W)))
        joint_rest += j
    rest_total = r.expected_approvals - lead.pos
    r.lead_success_rest = joint_rest / p_lead
    r.lead_failure_rest = (rest_total - joint_rest) / (1 - p_lead)
    if same_area_p:
        r.lead_area_pos_before = float(np.mean(same_area_p))
        r.lead_area_pos_after_fail = float(np.mean(
            [(pi - j) / (1 - p_lead) for pi, j in zip(same_area_p, same_area_joint)]))
    return r


# --------------------------------------------------------------------------- #
# the lens
# --------------------------------------------------------------------------- #
def analyze(profile, http=_http_json) -> dict:
    """Run the pipeline lens for a BusinessProfile. Returns {lines, synth, available}."""
    info = profile.info or {}
    try:
        sponsor, studies, truncated = fetch_trials(
            sponsor_candidates(profile.ticker, profile.name), http=http)
    except Exception as e:
        return {"available": False, "synth": {},
                "lines": [f"  R&D PIPELINE: ClinicalTrials.gov unavailable ({e})."]}
    if not studies:
        return {"available": False, "synth": {},
                "lines": [f"  R&D PIPELINE: no active industry-sponsored trials found for "
                          f"{sponsor_candidates(profile.ticker, profile.name)} — add the "
                          "ClinicalTrials.gov sponsor name to SPONSOR_ALIASES if this is wrong."]}
    progs = build_programs(studies)
    r = pipeline_math(progs)
    r.sponsor, r.n_trials, r.truncated = sponsor, len(studies), truncated
    return {"available": True, "lines": format_pipeline(r, profile, info),
            "synth": {"pipeline_programs": len(progs),
                      "pipeline_expected_approvals": round(r.expected_approvals, 2),
                      "pipeline_p_any": round(r.p_any_correlated, 3)}}


def _money(x: float) -> str:
    return f"${x / 1e9:,.1f}B" if abs(x) >= 1e9 else f"${x / 1e6:,.0f}M"


def format_pipeline(r: PipelineResult, profile, info: dict) -> list[str]:
    L = [f"  R&D PIPELINE (DORADO lens) — sponsor '{r.sponsor}', {r.n_trials} active trials"
         + (" (TRUNCATED at 500)" if r.truncated else "")]
    if not r.programs:
        L.append("    no phase 1-3 interventional programs found.")
        return L
    ph = Counter(p.phase for p in r.programs)
    ar = Counter(p.area for p in r.programs)
    L.append(f"    programs: {len(r.programs)} (P3 {ph[3]}, P2 {ph[2]}, P1 {ph[1]}) | areas: "
             + ", ".join(f"{a} {n}" for a, n in ar.most_common()))
    L.append(f"    expected approvals {r.expected_approvals:.2f} | P(>=1 approval): "
             f"{r.p_any_independent:.0%} if independent -> {r.p_any_correlated:.0%} correlated")
    if r.effective_shots is not None:
        L.append(f"    = about {r.effective_shots:.1f} independent shots, not {len(r.programs)} "
                 "(shared platform/area: diversification is smaller than it looks)")
    if r.lead is not None and r.lead_success_rest is not None:
        lead = r.lead
        L.append(f"    lead readout: {lead.label} (P{lead.phase}, {lead.area}, PoS {lead.pos:.0%})"
                 f" -> rest of pipeline expects {r.lead_success_rest:.2f} approvals if it "
                 f"succeeds, {r.lead_failure_rest:.2f} if it fails")
        if r.lead_area_pos_before is not None:
            L.append(f"      same-area programs' PoS {r.lead_area_pos_before:.1%} -> "
                     f"{r.lead_area_pos_after_fail:.1%} after a lead failure "
                     "(a readout reprices the company, not one drug)")
    mc, cash, debt = (info.get("marketCap"), info.get("totalCash"), info.get("totalDebt") or 0)
    if mc and cash is not None and r.expected_approvals > 0:
        ev = mc - cash + debt
        if ev <= 0:
            L.append(f"    market: EV {_money(ev)} — the stock trades at or below net cash; "
                     "the market assigns the pipeline no value")
        else:
            L.append(f"    market: EV {_money(ev)} = {_money(ev / r.expected_approvals)} per "
                     "expected approval (yardstick of what the price assumes, not a valuation)")
    fcf = info.get("freeCashflow")
    if cash and fcf is not None and fcf < 0:
        L.append(f"    cash runway: ~{cash / (-fcf / 12):.0f} months at trailing FCF burn"
                 + ("  <- dilution risk" if cash / (-fcf / 12) < 24 else ""))
    if profile.archetype == "pharma":
        L.append("    commercial products dominate value here; the DCF stays primary and "
                 "this is pipeline context only.")
    L.append(f"    assumptions: {PHASE_POS_SOURCE}; correlation {RHO_SOURCE}; "
             "programs = one investigational intervention per trial (heuristic).")
    return L
