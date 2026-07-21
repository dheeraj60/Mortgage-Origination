from typing import Any, Dict, List, Literal, Optional, TypedDict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from agents.base_agent import AgentBase
from services.chroma_service import upsert_agent_result


# ---------------------------
# Policy thresholds (adjust as needed)
# ---------------------------

CREDIT_SCORE_MIN = 660                 # minimum acceptable score
CREDIT_SCORE_BORDERLINE = 680          # borderline band (for WARNING)
MAX_DEFAULTS_FAIL = 2                  # >=2 defaults -> FAIL
MAX_DEFAULTS_WARN = 1                  # 1 default -> WARNING
MAX_CCJS_FAIL = 1                      # >=1 CCJ -> FAIL (strict)
MAX_CCJS_WARN = 0                      # >0 -> at least WARNING

# Approx credit utilization via commitments to gross income
UTILIZATION_WARN_RATIO = 0.3           # commitments/gross_monthly > 30% -> WARNING
UTILIZATION_FAIL_RATIO = 0.5           # > 50% -> FAIL

# Score impact weights
ISSUE_PENALTY = 0.08                   # per issue
EXCEPTION_PENALTY = 0.15               # per policy exception
MAX_ISSUE_PENALTY = 0.5
MAX_EXCEPTION_PENALTY = 0.6


# ---------------------------
# I/O Models
# ---------------------------

class Agent5Input(BaseModel):
    structured_package: Dict[str, Any] = Field(
        ...,
        description="Structured Application Package for a single application"
    )


class Agent5Output(BaseModel):
    application_id: Optional[str]
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    score: float
    confidence_score: float
    issues: List[str]
    policy_exceptions: List[str]
    summary: str
    validated_fields: List[str]
    credit_assessment_report: Dict[str, Any]
    agent_name: str = "credit-risk"


# ---------------------------
# State
# ---------------------------

class Agent5State(TypedDict, total=False):
    package: Dict[str, Any]
    scope: Dict[str, Any]
    issues: List[str]
    policy_exceptions: List[str]
    pending_info: List[str]
    validated_fields: List[str]

    # CRA extracted items
    credit_score: Optional[float]
    defaults: Optional[int]
    ccjs: Optional[int]
    bankrupt: Optional[bool]
    iva: Optional[bool]
    fraud_alert: Optional[bool]
    pep_match: Optional[bool]
    sanctions_match: Optional[bool]
    electoral_roll_ok: Optional[bool]

    # Computed signals
    utilization_ratio: Optional[float]
    risk_rating: Literal["Low", "Medium", "High"]

    # Recommendation
    ai_recommendation: Literal["Approve", "Refer", "Decline"]

    # Comparative analysis
    system_credit_decision: Optional[str]
    dip_credit_result: Optional[str]
    system_alignment: Optional[bool]

    # Final
    score: float
    confidence: float
    status: str
    summary: str
    credit_report: Dict[str, Any]


# ---------------------------
# Helpers
# ---------------------------

def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _safe_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        return int(float(x))
    except Exception:
        return None


def _truthy(x: Any) -> bool:
    if x is None:
        return False
    s = str(x).strip().lower()
    return s in {"yes", "y", "true", "1", "match", "positive", "found"}


def _falsy(x: Any) -> bool:
    if x is None:
        return False
    s = str(x).strip().lower()
    return s in {"no", "n", "false", "0", "clear", "none"}


# ---------------------------
# Graph nodes
# ---------------------------

def extract_scope(state: Agent5State) -> Agent5State:
    pkg = state.get("package", {})

    applicant = pkg.get("applicant_profile") or {}
    if isinstance(applicant, list):
        applicant = applicant[0] if applicant else {}

    prop = pkg.get("property_profile", {}) or {}
    fin = pkg.get("financial_profile", {}) or {}
    prod = pkg.get("product_profile", {}) or {}

    ext = pkg.get("external_reports", {}) or {}
    cra = ext.get("cra_report", {}) or {}

    # Attempt to read PEP / Sanctions from possible keys if present
    pep = ext.get("pep") or pkg.get("pep") or cra.get("pep")
    sanctions = ext.get("sanctions") or pkg.get("sanctions") or cra.get("sanctions") \
        or ext.get("pep_sanctions_result") or pkg.get("pep_sanctions_result")

    scope = {
        "application_id": pkg.get("application_id"),
        "applicant_name": applicant.get("name"),
        "dob": applicant.get("dob"),
        "employment_status": applicant.get("employment"),

        # Mortgage info
        "loan_amount": _safe_float(fin.get("loan_amount")),
        "monthly_mortgage_payment": _safe_float(fin.get("monthly_payment")),
        "gross_monthly_income": _safe_float(fin.get("gross_income")),
        "existing_commitments": _safe_float(applicant.get("existing_loan")) or 0.0
            + (_safe_float(applicant.get("existing_credit_card")) or 0.0),

        # CRA info
        "credit_score": _safe_float(cra.get("credit_score") or cra.get("Credit Score")),
        "defaults": _safe_int(cra.get("defaults") or cra.get("Defaults")),
        "ccjs": _safe_int(cra.get("ccjs") or cra.get("CCJs")),
        "bankruptcy": cra.get("bankruptcy") or cra.get("Bankruptcy"),
        "iva": cra.get("iva") or cra.get("IVA") or cra.get("Iva"),
        "fraud_alert": cra.get("fraud_alert") or cra.get("Fraud Alert"),
        "electoral_roll": cra.get("electoral_roll") or cra.get("Electoral Roll"),

        # System outputs
        "system_credit_decision": pkg.get("system_decision"),
        "credit_risk_grade": pkg.get("credit_risk_grade"),
        "dip_credit_result": cra.get("dip_decision") or cra.get("DIP Decision"),

        # Compliance
        "pep": pep,
        "sanctions": sanctions,
    }

    state["scope"] = scope
    state["issues"] = []
    state["policy_exceptions"] = []
    state["pending_info"] = []
    state["validated_fields"] = []
    return state


def analyze_cra_report(state: Agent5State) -> Agent5State:
    s = state["scope"]
    issues = state["issues"]
    validated = state["validated_fields"]
    pending = state["pending_info"]

    # Extract primary CRA fields
    credit_score = s.get("credit_score")
    defaults = s.get("defaults")
    ccjs = s.get("ccjs")
    bankrupt_flag = s.get("bankruptcy")
    iva_flag = s.get("iva")
    fraud_flag = s.get("fraud_alert")
    electoral = s.get("electoral_roll")

    # Record in state in normalized form
    state["credit_score"] = credit_score
    state["defaults"] = defaults
    state["ccjs"] = ccjs
    state["bankrupt"] = _truthy(bankrupt_flag) if bankrupt_flag is not None else None
    state["iva"] = _truthy(iva_flag) if iva_flag is not None else None
    state["fraud_alert"] = _truthy(fraud_flag) if fraud_flag is not None else None
    state["electoral_roll_ok"] = _truthy(electoral) if electoral is not None else None

    # Validate presence
    if credit_score is None:
        pending.append("Credit Score")
    else:
        validated.append("Credit Score")

    if defaults is None:
        pending.append("Defaults")
    else:
        validated.append("Defaults")

    if ccjs is None:
        pending.append("CCJs")
    else:
        validated.append("CCJs")

    # Bankrupt / IVA / Fraud can be optional; mark validated if present
    if bankrupt_flag is not None:
        validated.append("Bankruptcy")
    if iva_flag is not None:
        validated.append("IVA")
    if fraud_flag is not None:
        validated.append("Fraud Alert")
    if electoral is not None:
        validated.append("Electoral Roll")

    return state


def assess_credit_risk(state: Agent5State) -> Agent5State:
    s = state["scope"]
    issues = state["issues"]

    gross_monthly = s.get("gross_monthly_income")
    commitments = s.get("existing_commitments") or 0.0

    utilization_ratio = None
    if gross_monthly and gross_monthly > 0:
        utilization_ratio = commitments / gross_monthly
        if utilization_ratio > UTILIZATION_FAIL_RATIO:
            issues.append(f"High credit utilization: {round(utilization_ratio*100,1)}% of gross income")
        elif utilization_ratio > UTILIZATION_WARN_RATIO:
            issues.append(f"Elevated credit utilization: {round(utilization_ratio*100,1)}% of gross income")

    state["utilization_ratio"] = round(utilization_ratio, 3) if utilization_ratio is not None else None
    return state


def validate_policy_compliance(state: Agent5State) -> Agent5State:
    issues = state["issues"]
    exceptions = state["policy_exceptions"]

    score = state.get("credit_score")
    defaults = state.get("defaults")
    ccjs = state.get("ccjs")
    bankrupt = state.get("bankrupt")
    iva = state.get("iva")
    fraud = state.get("fraud_alert")

    pep = state["scope"].get("pep")
    sanctions = state["scope"].get("sanctions")

    # Credit score rules
    if score is not None:
        if score < CREDIT_SCORE_MIN:
            issues.append(f"Credit score below threshold: {score} < {CREDIT_SCORE_MIN}")
            exceptions.append("Credit score below minimum")
        elif score < CREDIT_SCORE_BORDERLINE:
            issues.append(f"Borderline credit score: {score}")

    # Defaults rules
    if defaults is not None:
        if defaults >= MAX_DEFAULTS_FAIL:
            issues.append(f"Number of defaults not acceptable: {defaults}")
            exceptions.append("Defaults policy breach")
        elif defaults >= MAX_DEFAULTS_WARN:
            issues.append(f"Default present: {defaults}")

    # CCJs rules
    if ccjs is not None:
        if ccjs > MAX_CCJS_WARN:
            if ccjs >= MAX_CCJS_FAIL:
                issues.append(f"CCJ present: {ccjs}")
                exceptions.append("CCJ policy breach")
            else:
                issues.append(f"CCJ present: {ccjs}")

    # Bankruptcy policy
    if bankrupt is True:
        issues.append("Bankruptcy recorded")
        exceptions.append("Bankruptcy not acceptable")

    # IVA policy
    if iva is True:
        issues.append("IVA recorded")
        exceptions.append("IVA not acceptable")

    # Fraud indicators
    if fraud is True:
        issues.append("Fraud indicator present")
        exceptions.append("Fraud indicator present")

    # PEP & Sanctions
    if pep is not None:
        if _truthy(pep):
            issues.append("PEP match")
            exceptions.append("PEP not acceptable")
    else:
        state["pending_info"].append("PEP result")

    if sanctions is not None:
        if _truthy(sanctions):
            issues.append("Sanctions match")
            exceptions.append("Sanctions not acceptable")
    else:
        state["pending_info"].append("Sanctions result")

    return state


def generate_recommendation(state: Agent5State) -> Agent5State:
    issues = state["issues"]
    exceptions = state["policy_exceptions"]

    # Default simple rule: any exception -> Decline, otherwise
    # many issues -> Refer, else Approve
    if len(exceptions) > 0:
        rec = "Decline"
    elif len(issues) > 2:
        rec = "Refer"
    elif any("Borderline" in i for i in issues):
        rec = "Refer"
    else:
        rec = "Approve"

    state["ai_recommendation"] = rec  # type: ignore
    return state


def compare_decisions(state: Agent5State) -> Agent5State:
    s = state["scope"]
    ai_rec = state.get("ai_recommendation")
    sys_dec = s.get("system_credit_decision")
    dip_res = s.get("dip_credit_result")

    state["system_credit_decision"] = sys_dec
    state["dip_credit_result"] = dip_res

    alignment = None
    if ai_rec and sys_dec:
        # Normalize: Approve/Approved map
        ai_norm = str(ai_rec).strip().lower()
        sys_norm = str(sys_dec).strip().lower()
        # simple mapping
        approve_words = {"approve", "approved", "pass"}
        refer_words = {"refer", "review"}
        decline_words = {"decline", "declined", "fail", "rejected"}

        def bucket(x: str) -> str:
            if x in approve_words:
                return "approve"
            if x in refer_words:
                return "refer"
            if x in decline_words:
                return "decline"
            return x

        alignment = bucket(ai_norm) == bucket(sys_norm)
        if not alignment:
            state["issues"].append("AI credit recommendation differs from system decision")

    state["system_alignment"] = alignment
    return state


def rate_risk(state: Agent5State) -> Agent5State:
    # Simple risk tiering by exceptions/issues/score
    exceptions = state.get("policy_exceptions", [])
    issues = state.get("issues", [])
    score = state.get("credit_score")

    if len(exceptions) > 0:
        risk = "High"
    elif (score is not None and score < CREDIT_SCORE_BORDERLINE) or len(issues) >= 3:
        risk = "Medium"
    else:
        risk = "Low"

    state["risk_rating"] = risk  # type: ignore
    return state


def score_and_decide(state: Agent5State) -> Agent5State:
    issues = state.get("issues", [])
    exceptions = state.get("policy_exceptions", [])
    pending = state.get("pending_info", [])

    score = 1.0
    score -= min(len(issues) * ISSUE_PENALTY, MAX_ISSUE_PENALTY)
    score -= min(len(exceptions) * EXCEPTION_PENALTY, MAX_EXCEPTION_PENALTY)
    score = max(0.0, min(1.0, score))

    confidence = score - (0.05 * len(pending))
    confidence = max(0.0, min(1.0, confidence))

    rec = state.get("ai_recommendation")
    if any(p in pending for p in ["Credit Score", "Defaults", "CCJs", "PEP result", "Sanctions result"]):
        status = "PENDING_INFORMATION"
        summary = "Insufficient credit data (CRA/Compliance) to complete assessment."
    elif len(exceptions) > 0 or (rec == "Decline"):
        status = "FAIL"
        summary = "Significant adverse credit or compliance matches; credit policy not satisfied."
    elif rec == "Refer" or any("Borderline" in i for i in issues):
        status = "WARNING"
        summary = "Borderline credit profile or increased risk indicators; referral recommended."
    else:
        status = "PASS"
        summary = "Credit profile meets lending policy and risk is acceptable."

    state["score"] = round(score, 4)
    state["confidence"] = round(confidence, 4)
    state["status"] = status
    state["summary"] = summary
    return state


def build_report(state: Agent5State) -> Agent5State:
    s = state.get("scope", {})
    report = {
        "credit_score_analysis": {
            "credit_score": state.get("credit_score"),
            "threshold": CREDIT_SCORE_MIN,
            "borderline_from": CREDIT_SCORE_BORDERLINE,
        },
        "adverse_credit_summary": {
            "defaults": state.get("defaults"),
            "ccjs": state.get("ccjs"),
            "bankruptcy": state.get("bankrupt"),
            "iva": state.get("iva"),
            "fraud_alert": state.get("fraud_alert"),
        },
        "credit_behaviour_analysis": {
            "utilization_ratio": state.get("utilization_ratio"),
            "electoral_roll_ok": state.get("electoral_roll_ok"),
        },
        "credit_risk_rating": state.get("risk_rating", "Medium"),
        "policy_exceptions": state.get("policy_exceptions", []),
        "system": {
            "system_credit_decision": state.get("system_credit_decision"),
            "dip_credit_result": state.get("dip_credit_result"),
            "alignment": state.get("system_alignment"),
        },
        "ai_recommendation": state.get("ai_recommendation", "Refer"),
    }
    state["credit_report"] = report
    return state


# ---------------------------
# Agent class + Router
# ---------------------------

class CreditRiskAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("credit-risk")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=Agent5Output, summary="Run Credit Risk Assessment Agent")
        async def run(payload: Agent5Input) -> Agent5Output:
            package = payload.structured_package
            if not isinstance(package, dict):
                raise HTTPException(status_code=400, detail="structured_package must be an object")

            out: Agent5State = self.graph.invoke({"package": package})

            response = Agent5Output(
                application_id=package.get("application_id"),
                status=out["status"],  # type: ignore
                score=out["score"],  # type: ignore
                confidence_score=round(out["confidence"] * 100.0, 2),  # display as percentage
                issues=out.get("issues", []),  # type: ignore
                policy_exceptions=out.get("policy_exceptions", []),  # type: ignore
                summary=out.get("summary", ""),  # type: ignore
                validated_fields=out.get("validated_fields", []),  # type: ignore
                credit_assessment_report=out.get("credit_report", {}),  # type: ignore
            )

            # Persist to Chroma (best-effort)
            try:
                payload_to_store = response.model_dump() if hasattr(response, "model_dump") else response.dict()
                upsert_agent_result(
                    application_id=response.application_id or "unknown",
                    agent_name="credit-risk",
                    result=payload_to_store,
                )
            except Exception:
                pass

            return response

    def _build_graph(self):
        g = StateGraph(Agent5State)
        g.add_node("extract_scope", extract_scope)
        g.add_node("analyze_cra_report", analyze_cra_report)
        g.add_node("assess_credit_risk", assess_credit_risk)
        g.add_node("validate_policy_compliance", validate_policy_compliance)
        g.add_node("generate_recommendation", generate_recommendation)
        g.add_node("compare_decisions", compare_decisions)
        g.add_node("rate_risk", rate_risk)
        g.add_node("score_and_decide", score_and_decide)
        g.add_node("build_report", build_report)

        g.set_entry_point("extract_scope")
        g.add_edge("extract_scope", "analyze_cra_report")
        g.add_edge("analyze_cra_report", "assess_credit_risk")
        g.add_edge("assess_credit_risk", "validate_policy_compliance")
        g.add_edge("validate_policy_compliance", "generate_recommendation")
        g.add_edge("generate_recommendation", "compare_decisions")
        g.add_edge("compare_decisions", "rate_risk")
        g.add_edge("rate_risk", "score_and_decide")
        g.add_edge("score_and_decide", "build_report")
        g.add_edge("build_report", END)

        return g.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = CreditRiskAgent()
router = agent.get_router()