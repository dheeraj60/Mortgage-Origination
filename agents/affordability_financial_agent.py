from typing import Any, Dict, List, Literal, Optional, TypedDict
from math import isfinite

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from agents.base_agent import AgentBase
from services.chroma_service import upsert_agent_result


# ---------------------------
# Policy thresholds and caps (tune as needed)
# ---------------------------

# Income caps (as a fraction of base salary that can be counted)
BONUS_CAP_RATIO = 0.5
COMMISSION_CAP_RATIO = 0.3
OVERTIME_CAP_RATIO = 0.2

# Income inclusion ratios (for variable income sources)
RENTAL_INCOME_ALLOWED_RATIO = 0.75
OTHER_INCOME_ALLOWED_RATIO = 0.5

# Self-employed adjustment (if employment indicates self-employed)
SELF_EMPLOYED_MULTIPLIER = 0.8

# Take-home approximation if net income not provided (very rough, for dev/testing)
NET_TAKEHOME_RATIO = 0.75

# Affordability policy thresholds
MIN_DISPOSABLE_MONTHLY = 500.0
MIN_AFFORDABILITY_SURPLUS = 200.0
MAX_LTI = 4.5
MAX_DTI_PERCENT = 40.0  # percent

# Stress testing
STRESS_RATE_ADD = 3.0        # add-on to current interest rate (percent points)
STRESS_RATE_FALLBACK = 7.0   # if current interest is missing

# Comparison tolerances against system outputs
DISPOSABLE_TOLERANCE = 100.0        # currency units
LTI_TOLERANCE = 0.2                 # absolute
DTI_TOLERANCE_PERCENT = 3.0         # percentage points
STRESS_PAYMENT_TOLERANCE = 50.0     # currency units


# ---------------------------
# I/O Models
# ---------------------------

class Agent4Input(BaseModel):
    structured_package: Dict[str, Any] = Field(
        ...,
        description="Structured Application Package from prior agent(s) for a single application"
    )


class Agent4Output(BaseModel):
    application_id: Optional[str]
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    score: float
    confidence_score: float
    issues: List[str]
    policy_exceptions: List[str]
    summary: str
    validated_fields: List[str]
    affordability_report: Dict[str, Any]
    financial_assessment: Dict[str, Any]
    agent_name: str = "affordability-financial"


# ---------------------------
# LangGraph State
# ---------------------------

class Agent4State(TypedDict, total=False):
    package: Dict[str, Any]
    scope: Dict[str, Any]
    issues: List[str]
    policy_exceptions: List[str]
    pending_info: List[str]
    validated_fields: List[str]

    # Computed values
    gross_monthly_calc: Optional[float]
    net_monthly_calc: Optional[float]
    commitments_monthly: float
    mortgage_monthly: Optional[float]
    disposable_monthly_calc: Optional[float]
    surplus_monthly_calc: Optional[float]
    lti_calc: Optional[float]
    dti_percent_calc: Optional[float]
    disposable_ratio: Optional[float]
    affordability_ratio: Optional[float]
    stress_rate: Optional[float]
    stressed_payment: Optional[float]
    stressed_disposable: Optional[float]
    stressed_surplus: Optional[float]

    # System values for comparison
    sys_disposable: Optional[float]
    sys_lti: Optional[float]
    sys_dti_percent: Optional[float]
    sys_stress_payment: Optional[float]

    # Flags
    affordability_ok: bool
    stress_ok: bool
    ratios_ok: bool

    # Final
    score: float
    confidence: float
    status: str
    summary: str
    affordability_report: Dict[str, Any]
    financial_assessment: Dict[str, Any]


# ---------------------------
# Helpers
# ---------------------------

def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        v = float(x)
        return v if isfinite(v) else None
    except Exception:
        return None


def _amortized_monthly_payment(principal: float, rate_percent: float, term_years: float) -> Optional[float]:
    try:
        if principal is None or rate_percent is None or term_years is None:
            return None
        n = int(float(term_years) * 12)
        r = float(rate_percent) / 100.0 / 12.0
        if n <= 0:
            return None
        if r == 0:
            return principal / n
        return principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
    except Exception:
        return None


def _truthy(x: Any) -> bool:
    if x is None:
        return False
    s = str(x).strip().lower()
    return s in {"yes", "y", "true", "1", "uploaded", "pass"}


# ---------------------------
# Graph nodes
# ---------------------------

def extract_scope(state: Agent4State) -> Agent4State:
    pkg = state.get("package", {})

    applicant = pkg.get("applicant_profile")
    if isinstance(applicant, list):
        applicant = applicant[0] if applicant else {}
    elif not isinstance(applicant, dict):
        applicant = {}

    fin = pkg.get("financial_profile", {}) or {}
    prod = pkg.get("product_profile", {}) or {}

    # Income inputs (use whatever is available)
    salary_annual = _safe_float(applicant.get("annual_income"))
    bonus_annual = _safe_float(applicant.get("bonus"))
    commission_annual = _safe_float(applicant.get("commission_annual"))
    overtime_monthly = _safe_float(applicant.get("overtime_monthly"))
    rental_income_monthly = _safe_float(applicant.get("rental_income_monthly"))
    other_income_monthly = _safe_float(applicant.get("other_income_monthly"))

    # System-provided monthly incomes (if any)
    sys_gross_monthly = _safe_float(fin.get("gross_income"))
    sys_net_monthly = _safe_float(fin.get("net_income"))

    # Commitments and expenses
    # Prefer explicit monthly fields if present; fallback to generic "expenditure" as living expenses
    existing_commitments_monthly = _safe_float(fin.get("other_monthly_commitments")) \
        or _safe_float(applicant.get("existing_commitments_monthly")) \
        or 0.0

    child_maintenance = _safe_float(applicant.get("child_maintenance_monthly")) or 0.0
    insurance = _safe_float(applicant.get("insurance_monthly")) or 0.0
    living_expenses = _safe_float(applicant.get("living_expenses_monthly")) \
        or _safe_float(applicant.get("expenditure")) or 0.0

    # Mortgage details
    loan_amount = _safe_float(fin.get("loan_amount"))
    interest_rate = _safe_float(prod.get("interest_rate"))
    loan_term = _safe_float(fin.get("loan_term_years") or fin.get("loan_term"))
    mortgage_monthly = _safe_float(fin.get("monthly_payment"))

    # System outputs
    sys_aff_result = fin.get("affordability_result") or fin.get("affodrability_result")
    sys_disposable = _safe_float(fin.get("disposable_income"))
    sys_lti = _safe_float(fin.get("lti"))
    sys_dti_percent = _safe_float(fin.get("dti"))
    sys_stress_payment = _safe_float(fin.get("stress_payment"))

    scope = {
        "employment": applicant.get("employment"),
        "salary_annual": salary_annual,
        "bonus_annual": bonus_annual,
        "commission_annual": commission_annual,
        "overtime_monthly": overtime_monthly,
        "rental_income_monthly": rental_income_monthly,
        "other_income_monthly": other_income_monthly,
        "sys_gross_monthly": sys_gross_monthly,
        "sys_net_monthly": sys_net_monthly,
        "existing_commitments_monthly": existing_commitments_monthly,
        "child_maintenance": child_maintenance,
        "insurance": insurance,
        "living_expenses": living_expenses,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "loan_term": loan_term,
        "mortgage_monthly": mortgage_monthly,
        "sys_aff_result": sys_aff_result,
        "sys_disposable": sys_disposable,
        "sys_lti": sys_lti,
        "sys_dti_percent": sys_dti_percent,
        "sys_stress_payment": sys_stress_payment,
        "application_id": pkg.get("application_id"),
    }

    state["scope"] = scope
    state["issues"] = []
    state["policy_exceptions"] = []
    state["pending_info"] = []
    state["validated_fields"] = []
    return state


def validate_income(state: Agent4State) -> Agent4State:
    s = state["scope"]
    issues = state["issues"]
    exceptions = state["policy_exceptions"]
    pending = state["pending_info"]
    validated = state["validated_fields"]

    emp = str(s.get("employment") or "").lower()
    is_self_employed = "self" in emp and "employ" in emp  # naive match for "Self Employed"

    salary_annual = s.get("salary_annual")
    bonus_annual = s.get("bonus_annual") or 0.0
    commission_annual = s.get("commission_annual") or 0.0
    overtime_monthly = s.get("overtime_monthly") or 0.0
    rental_monthly = s.get("rental_income_monthly") or 0.0
    other_monthly = s.get("other_income_monthly") or 0.0

    # Check salary presence
    if salary_annual is None:
        pending.append("Basic salary")
        base_monthly = 0.0
    else:
        validated.append("Basic salary")
        base_monthly = salary_annual / 12.0

    # Cap bonus/commission/overtime relative to base salary
    bonus_monthly = min(bonus_annual / 12.0 if bonus_annual else 0.0, BONUS_CAP_RATIO * base_monthly)
    commission_monthly = min(commission_annual / 12.0 if commission_annual else 0.0, COMMISSION_CAP_RATIO * base_monthly)
    overtime_monthly_capped = min(overtime_monthly, OVERTIME_CAP_RATIO * base_monthly)

    # Income inclusions
    rental_monthly_included = RENTAL_INCOME_ALLOWED_RATIO * rental_monthly
    other_monthly_included = OTHER_INCOME_ALLOWED_RATIO * other_monthly

    earned_income_monthly = base_monthly + bonus_monthly + commission_monthly + overtime_monthly_capped

    if is_self_employed:
        validated.append("Self-employed adjustment")
        earned_income_monthly *= SELF_EMPLOYED_MULTIPLIER

    gross_monthly_calc = earned_income_monthly + rental_monthly_included + other_monthly_included

    # If system gross is present, mark validated
    if s.get("sys_gross_monthly") is not None:
        validated.append("Gross income (system)")

    state["gross_monthly_calc"] = round(gross_monthly_calc, 2)
    return state


def validate_expenditure(state: Agent4State) -> Agent4State:
    s = state["scope"]
    validated = state["validated_fields"]

    commitments = (s.get("existing_commitments_monthly") or 0.0) \
        + (s.get("child_maintenance") or 0.0) \
        + (s.get("insurance") or 0.0) \
        + (s.get("living_expenses") or 0.0)

    state["commitments_monthly"] = round(commitments, 2)
    validated.extend(["Commitments", "Living expenses"])
    return state


def recalc_affordability(state: Agent4State) -> Agent4State:
    s = state["scope"]
    issues = state["issues"]
    pending = state["pending_info"]
    validated = state["validated_fields"]

    gross_monthly_calc = state.get("gross_monthly_calc")
    net_monthly_sys = s.get("sys_net_monthly")

    # Estimate net if not provided
    if net_monthly_sys is None:
        if gross_monthly_calc is None:
            pending.append("Income (net or gross)")
            net_monthly_calc = None
        else:
            net_monthly_calc = gross_monthly_calc * NET_TAKEHOME_RATIO
    else:
        net_monthly_calc = net_monthly_sys
        validated.append("Net income (system)")

    mortgage_monthly = s.get("mortgage_monthly")
    if mortgage_monthly is None:
        # If term/rate/loan available, we could compute; otherwise mark pending
        if all(v is not None for v in [s.get("loan_amount"), s.get("interest_rate"), s.get("loan_term")]):
            mortgage_monthly = _amortized_monthly_payment(s["loan_amount"], s["interest_rate"], s["loan_term"])
        if mortgage_monthly is None:
            pending.append("Monthly repayment")

    commitments = state.get("commitments_monthly") or 0.0

    disposable = None
    surplus = None
    if net_monthly_calc is not None and mortgage_monthly is not None:
        disposable = net_monthly_calc - commitments - mortgage_monthly
        surplus = disposable - MIN_DISPOSABLE_MONTHLY

    state["net_monthly_calc"] = round(net_monthly_calc, 2) if net_monthly_calc is not None else None
    state["mortgage_monthly"] = round(mortgage_monthly, 2) if mortgage_monthly is not None else None
    state["disposable_monthly_calc"] = round(disposable, 2) if disposable is not None else None
    state["surplus_monthly_calc"] = round(surplus, 2) if surplus is not None else None
    return state


def compute_ratios(state: Agent4State) -> Agent4State:
    s = state["scope"]
    issues = state["issues"]
    validated = state["validated_fields"]

    loan_amount = s.get("loan_amount")
    gross_monthly_calc = state.get("gross_monthly_calc")
    net_monthly_calc = state.get("net_monthly_calc")
    commitments = state.get("commitments_monthly") or 0.0
    mortgage_monthly = state.get("mortgage_monthly")

    annual_gross_calc = None
    if gross_monthly_calc is not None:
        annual_gross_calc = gross_monthly_calc * 12.0

    lti_calc = None
    if loan_amount is not None and annual_gross_calc and annual_gross_calc > 0:
        lti_calc = loan_amount / annual_gross_calc
        validated.append("LTI")

    dti_percent_calc = None
    if net_monthly_calc and net_monthly_calc > 0 and mortgage_monthly is not None:
        dti_percent_calc = 100.0 * ((commitments + mortgage_monthly) / net_monthly_calc)
        validated.append("DTI")

    disposable = state.get("disposable_monthly_calc")
    disposable_ratio = None
    if net_monthly_calc and net_monthly_calc > 0 and disposable is not None:
        disposable_ratio = disposable / net_monthly_calc

    affordability_ratio = None
    if disposable is not None and mortgage_monthly not in (None, 0):
        affordability_ratio = disposable / mortgage_monthly

    state["lti_calc"] = round(lti_calc, 3) if lti_calc is not None else None
    state["dti_percent_calc"] = round(dti_percent_calc, 2) if dti_percent_calc is not None else None
    state["disposable_ratio"] = round(disposable_ratio, 3) if disposable_ratio is not None else None
    state["affordability_ratio"] = round(affordability_ratio, 3) if affordability_ratio is not None else None
    return state


def stress_testing(state: Agent4State) -> Agent4State:
    s = state["scope"]
    issues = state["issues"]
    validated = state["validated_fields"]

    loan_amount = s.get("loan_amount")
    loan_term = s.get("loan_term")
    base_rate = s.get("interest_rate")
    net_monthly = state.get("net_monthly_calc")
    commitments = state.get("commitments_monthly") or 0.0

    if base_rate is None and loan_amount is not None:
        issues.append("Interest rate missing; using fallback for stress test")

    stress_rate = (base_rate + STRESS_RATE_ADD) if base_rate is not None else STRESS_RATE_FALLBACK
    stressed_payment = None
    if loan_amount is not None and loan_term is not None:
        stressed_payment = _amortized_monthly_payment(loan_amount, stress_rate, loan_term)

    stressed_disposable = None
    stressed_surplus = None
    if stressed_payment is not None and net_monthly is not None:
        stressed_disposable = net_monthly - commitments - stressed_payment
        stressed_surplus = stressed_disposable - MIN_AFFORDABILITY_SURPLUS

    state["stress_rate"] = round(stress_rate, 3) if stress_rate is not None else None
    state["stressed_payment"] = round(stressed_payment, 2) if stressed_payment is not None else None
    state["stressed_disposable"] = round(stressed_disposable, 2) if stressed_disposable is not None else None
    state["stressed_surplus"] = round(stressed_surplus, 2) if stressed_surplus is not None else None
    return state


def compare_with_system(state: Agent4State) -> Agent4State:
    s = state["scope"]
    issues = state["issues"]

    # Store system values in state for output
    state["sys_disposable"] = s.get("sys_disposable")
    state["sys_lti"] = s.get("sys_lti")
    state["sys_dti_percent"] = s.get("sys_dti_percent")
    state["sys_stress_payment"] = s.get("sys_stress_payment")

    # Compare with tolerances
    if s.get("sys_disposable") is not None and state.get("disposable_monthly_calc") is not None:
        delta = abs(s["sys_disposable"] - state["disposable_monthly_calc"])
        if delta > DISPOSABLE_TOLERANCE:
            issues.append(f"Disposable income differs by {round(delta, 2)} beyond tolerance")

    if s.get("sys_lti") is not None and state.get("lti_calc") is not None:
        delta = abs(s["sys_lti"] - state["lti_calc"])
        if delta > LTI_TOLERANCE:
            issues.append(f"LTI differs by {round(delta, 3)} beyond tolerance")

    if s.get("sys_dti_percent") is not None and state.get("dti_percent_calc") is not None:
        delta = abs(s["sys_dti_percent"] - state["dti_percent_calc"])
        if delta > DTI_TOLERANCE_PERCENT:
            issues.append(f"DTI% differs by {round(delta, 2)} beyond tolerance")

    if s.get("sys_stress_payment") is not None and state.get("stressed_payment") is not None:
        delta = abs(s["sys_stress_payment"] - state["stressed_payment"])
        if delta > STRESS_PAYMENT_TOLERANCE:
            issues.append(f"Stress payment differs by {round(delta, 2)} beyond tolerance")

    return state


def score_and_decide(state: Agent4State) -> Agent4State:
    issues = state.get("issues", [])
    exceptions = state.get("policy_exceptions", [])
    pending = state.get("pending_info", [])

    disposable = state.get("disposable_monthly_calc")
    surplus = state.get("surplus_monthly_calc")
    lti = state.get("lti_calc")
    dti_percent = state.get("dti_percent_calc")
    stressed_surplus = state.get("stressed_surplus")

    affordability_ok = True
    stress_ok = True
    ratios_ok = True

    # Affordability checks
    if disposable is None:
        affordability_ok = False
    else:
        if disposable <= 0:
            issues.append("Negative or zero disposable income")
            exceptions.append("Affordability failed")
            affordability_ok = False
        if surplus is not None and surplus < 0:
            issues.append("Insufficient surplus after minimum disposable threshold")
            affordability_ok = False

    # Ratio checks
    if lti is not None and lti > (MAX_LTI + 0.05):
        issues.append(f"LTI exceeds maximum policy: {round(lti, 2)} > {MAX_LTI}")
        exceptions.append("LTI policy breach")
        ratios_ok = False

    if dti_percent is not None and dti_percent > (MAX_DTI_PERCENT + 1.0):
        issues.append(f"DTI exceeds maximum policy: {round(dti_percent, 1)}% > {MAX_DTI_PERCENT}%")
        exceptions.append("DTI policy breach")
        ratios_ok = False

    # Stress checks
    if stressed_surplus is None:
        stress_ok = False
    else:
        if stressed_surplus < 0:
            issues.append("Stress test failed (negative stressed surplus)")
            exceptions.append("Stress affordability breach")
            stress_ok = False

    # Determine status and score
    score = 1.0
    # Penalize issues and exceptions
    score -= min(0.06 * len(issues), 0.4)
    score -= min(0.12 * len(exceptions), 0.5)

    # Penalize non-ok flags
    if not affordability_ok:
        score -= 0.2
    if not ratios_ok:
        score -= 0.2
    if not stress_ok:
        score -= 0.2

    score = max(0.0, min(1.0, score))

    confidence = score - (0.05 * len(pending))
    confidence = max(0.0, min(1.0, confidence))

    # Status decision
    critical_pending = {"Basic salary", "Monthly repayment", "Income (net or gross)"}
    if any(p in critical_pending for p in pending):
        status = "PENDING_INFORMATION"
        summary = "Missing key financial inputs; cannot complete affordability assessment."
    elif not affordability_ok or not ratios_ok or not stress_ok:
        status = "FAIL"
        summary = "Affordability failed due to policy breaches or stress test failure."
    elif any("differs by" in i for i in issues) or (lti and (MAX_LTI - 0.2) < lti <= MAX_LTI) or (dti_percent and MAX_DTI_PERCENT <= dti_percent <= MAX_DTI_PERCENT + 1.0):
        status = "WARNING"
        summary = "Borderline affordability or small calculation discrepancies detected."
    else:
        status = "PASS"
        summary = "Affordability confirmed; financial policies satisfied."

    state["affordability_ok"] = affordability_ok
    state["stress_ok"] = stress_ok
    state["ratios_ok"] = ratios_ok
    state["score"] = round(score, 4)
    state["confidence"] = round(confidence, 4)
    state["status"] = status
    state["summary"] = summary
    return state


def build_report(state: Agent4State) -> Agent4State:
    aff_report = {
        "monthly_affordability": state.get("mortgage_monthly"),
        "disposable_income": state.get("disposable_monthly_calc"),
        "surplus": state.get("surplus_monthly_calc"),
        "stress_rate": state.get("stress_rate"),
        "stressed_payment": state.get("stressed_payment"),
        "stressed_disposable": state.get("stressed_disposable"),
        "stressed_surplus": state.get("stressed_surplus"),
        "system": {
            "disposable_income": state.get("sys_disposable"),
            "lti": state.get("sys_lti"),
            "dti_percent": state.get("sys_dti_percent"),
            "stress_payment": state.get("sys_stress_payment"),
        },
    }

    financial_assessment = {
        "income": {
            "gross_monthly_calc": state.get("gross_monthly_calc"),
            "net_monthly_calc": state.get("net_monthly_calc"),
            "commitments_monthly": state.get("commitments_monthly"),
        },
        "ratios": {
            "lti_calc": state.get("lti_calc"),
            "dti_percent_calc": state.get("dti_percent_calc"),
            "disposable_ratio": state.get("disposable_ratio"),
            "affordability_ratio": state.get("affordability_ratio"),
        },
        "flags": {
            "affordability_ok": state.get("affordability_ok"),
            "ratios_ok": state.get("ratios_ok"),
            "stress_ok": state.get("stress_ok"),
        },
        "issues": state.get("issues", []),
        "policy_exceptions": state.get("policy_exceptions", []),
    }

    state["affordability_report"] = aff_report
    state["financial_assessment"] = financial_assessment
    return state


# ---------------------------
# Agent class + Router
# ---------------------------

class AffordabilityFinancialAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("affordability-financial")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=Agent4Output, summary="Run Affordability & Financial Assessment Agent")
        async def run(payload: Agent4Input) -> Agent4Output:
            package = payload.structured_package
            if not isinstance(package, dict):
                raise HTTPException(status_code=400, detail="structured_package must be an object")

            initial: Agent4State = {"package": package}
            out: Agent4State = self.graph.invoke(initial)

            response = Agent4Output(
                application_id=package.get("application_id"),
                status=out["status"],  # type: ignore
                score=out["score"],  # type: ignore
                confidence_score=round(out["confidence"] * 100.0, 2),  # percentage display
                issues=out.get("issues", []),  # type: ignore
                policy_exceptions=out.get("policy_exceptions", []),  # type: ignore
                summary=out.get("summary", ""),  # type: ignore
                validated_fields=out.get("validated_fields", []),  # type: ignore
                affordability_report=out.get("affordability_report", {}),  # type: ignore
                financial_assessment=out.get("financial_assessment", {}),  # type: ignore
            )

            # Persist to Chroma (best-effort, non-blocking)
            try:
                payload_to_store = response.model_dump() if hasattr(response, "model_dump") else response.dict()
                upsert_agent_result(
                    application_id=response.application_id or "unknown",
                    agent_name="affordability-financial",
                    result=payload_to_store,
                )
            except Exception:
                pass

            return response

    def _build_graph(self):
        g = StateGraph(Agent4State)
        g.add_node("extract_scope", extract_scope)
        g.add_node("validate_income", validate_income)
        g.add_node("validate_expenditure", validate_expenditure)
        g.add_node("recalc_affordability", recalc_affordability)
        g.add_node("compute_ratios", compute_ratios)
        g.add_node("stress_testing", stress_testing)
        g.add_node("compare_with_system", compare_with_system)
        g.add_node("score_and_decide", score_and_decide)
        g.add_node("build_report", build_report)

        g.set_entry_point("extract_scope")
        g.add_edge("extract_scope", "validate_income")
        g.add_edge("validate_income", "validate_expenditure")
        g.add_edge("validate_expenditure", "recalc_affordability")
        g.add_edge("recalc_affordability", "compute_ratios")
        g.add_edge("compute_ratios", "stress_testing")
        g.add_edge("stress_testing", "compare_with_system")
        g.add_edge("compare_with_system", "score_and_decide")
        g.add_edge("score_and_decide", "build_report")
        g.add_edge("build_report", END)
        return g.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = AffordabilityFinancialAgent()
router = agent.get_router()