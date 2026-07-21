from typing import Any, Dict, List, Literal, Optional, TypedDict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from agents.base_agent import AgentBase
from services.chroma_service import upsert_agent_result


# ---------------------------
# Policy thresholds and rules (tune as needed)
# ---------------------------

ALLOWED_PROPERTY_TYPES = {
    "Detached",
    "Semi Detached",
    "Semi-Detached",
    "Flat",
    "Semi Detached",
}

ALLOWED_CONSTRUCTION = {
    "Standard",
}

ALLOWED_TENURES = {
    "Freehold",
    "Leasehold",
}

MIN_PROPERTY_VALUE = 40000.0
MAX_PROPERTY_VALUE = 5000000.0

# AVM checks
AVM_TOLERANCE_PCT = 0.10  # 10% tolerance between AVM and declared value
AVM_CONFIDENCE_ACCEPT = {"A", "B"}  # acceptable confidence letters
AVM_CONFIDENCE_WARN = {"C"}         # warning band letters

# Lending policy
MAX_LTV = 0.90
MIN_DEPOSIT_RATIO = 0.10

# EPC requirement (C or better is preferred)
EPC_ORDER = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1, "F": 0, "G": -1}
EPC_MIN_PASS = "C"

# Scoring weights
ISSUE_PENALTY = 0.08
EXCEPTION_PENALTY = 0.12
MAX_ISSUE_PENALTY = 0.5
MAX_EXCEPTION_PENALTY = 0.5


# ---------------------------
# I/O Models
# ---------------------------

class Agent6Input(BaseModel):
    structured_package: Dict[str, Any] = Field(
        ...,
        description="Structured Application Package for a single application"
    )


class Agent6Output(BaseModel):
    application_id: Optional[str]
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    score: float
    confidence_score: float
    issues: List[str]
    policy_exceptions: List[str]
    summary: str
    validated_fields: List[str]
    property_assessment_report: Dict[str, Any]
    agent_name: str = "property-valuation"


# ---------------------------
# State
# ---------------------------

class Agent6State(TypedDict, total=False):
    package: Dict[str, Any]
    scope: Dict[str, Any]
    issues: List[str]
    policy_exceptions: List[str]
    pending_info: List[str]
    validated_fields: List[str]

    # Derived/calculated
    ltv_calc: Optional[float]
    deposit_ratio_calc: Optional[float]
    avm_diff_pct: Optional[float]
    risk_rating: Literal["Low", "Medium", "High"]

    # Decision alignment
    system_valuation_decision: Optional[str]
    system_avm_acceptance: Optional[str]
    ai_recommendation: Literal["Accept AVM", "Request physical valuation", "Refer to property specialist", "Decline security"]

    # Final
    score: float
    confidence: float
    status: str
    summary: str
    property_report: Dict[str, Any]


# ---------------------------
# Helpers
# ---------------------------

def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(str(x).replace(",", "").strip())
    except Exception:
        return None


def _norm_str(x: Any) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    return s if s else None


def _epc_value(epc: Optional[str]) -> Optional[int]:
    if epc is None:
        return None
    key = str(epc).strip().upper()
    return EPC_ORDER.get(key)


def _truthy(x: Any) -> bool:
    if x is None:
        return False
    s = str(x).strip().lower()
    return s in {"yes", "y", "true", "1", "uploaded", "present", "provided"}


# ---------------------------
# Graph nodes
# ---------------------------

def extract_scope(state: Agent6State) -> Agent6State:
    pkg = state.get("package", {}) or {}

    # Property profile
    prop = pkg.get("property_profile", {}) or {}
    # Financial
    fin = pkg.get("financial_profile", {}) or {}
    # External AVM
    ext = pkg.get("external_reports", {}) or {}
    avm = ext.get("avm_report", {}) or {}

    scope = {
        "application_id": pkg.get("application_id"),
        "address": _norm_str(prop.get("address")),
        "property_value": _safe_float(prop.get("value") or prop.get("property_value")),
        "purchase_price": _safe_float(prop.get("purchase_price")),
        "property_type": _norm_str(prop.get("type") or prop.get("property_type")),
        "construction": _norm_str(prop.get("construction") or prop.get("property_construction")),
        "tenure": _norm_str(prop.get("tenure") or prop.get("property_tenure")),
        "epc": _norm_str(prop.get("epc") or prop.get("property_epc")),
        "year_built": _norm_str(prop.get("year_built")),
        "bedrooms": _safe_float(prop.get("bedrooms")),

        "loan_amount": _safe_float(fin.get("loan_amount")),
        "ltv_reported": _safe_float(fin.get("ltv")),
        "deposit": _safe_float(fin.get("deposit")),
        "mortgage_purpose": _norm_str(pkg.get("mortgage_purpose")),

        "avm_value": _safe_float(avm.get("value") or avm.get("avm_value")),
        "avm_confidence": _norm_str(avm.get("confidence") or avm.get("confidence_score")),
        "avm_provider": _norm_str(avm.get("provider")),
        "physical_valuation": _norm_str(avm.get("physical_valuation")),

        # System outputs if present
        "system_valuation_decision": _norm_str(pkg.get("valuation_decision") or ext.get("valuation_decision")),
        "system_avm_acceptance": _norm_str(pkg.get("avm_acceptance_result") or ext.get("avm_acceptance_result")),
        "property_risk": _norm_str(avm.get("property_risk")),
        "ex_local_authority": _norm_str(prop.get("ex_local_authority")),
        "high_rise": _norm_str(prop.get("high_rise")),
    }

    state["scope"] = scope
    state["issues"] = []
    state["policy_exceptions"] = []
    state["pending_info"] = []
    state["validated_fields"] = []
    return state


def validate_property_info(state: Agent6State) -> Agent6State:
    s = state["scope"]
    issues = state["issues"]
    exceptions = state["policy_exceptions"]
    pending = state["pending_info"]
    validated = state["validated_fields"]

    # Basic presence and value checks
    if s.get("address"):
        validated.append("Property Address")
    else:
        pending.append("Property Address")

    pv = s.get("property_value")
    if pv is None:
        pending.append("Property Value")
    else:
        validated.append("Property Value")
        if pv < MIN_PROPERTY_VALUE or pv > MAX_PROPERTY_VALUE:
            issues.append("Property value outside acceptable range")
            exceptions.append("Property value policy breach")

    pp = s.get("purchase_price")
    if pp is not None:
        validated.append("Purchase Price")

    ptype = s.get("property_type")
    if ptype is None:
        pending.append("Property Type")
    else:
        validated.append("Property Type")
        if ptype not in ALLOWED_PROPERTY_TYPES:
            issues.append(f"Non-standard or disallowed property type: {ptype}")
            # treat as review unless policy exception elsewhere

    constr = s.get("construction")
    if constr is None:
        pending.append("Construction Type")
    else:
        validated.append("Construction Type")
        if constr not in ALLOWED_CONSTRUCTION:
            issues.append(f"Non-standard construction: {constr}")
            exceptions.append("Non-standard construction policy")

    ten = s.get("tenure")
    if ten is None:
        pending.append("Tenure")
    else:
        validated.append("Tenure")
        if ten not in ALLOWED_TENURES:
            issues.append(f"Unsupported tenure: {ten}")
            exceptions.append("Tenure policy breach")

    # EPC
    epc = s.get("epc")
    if epc is None:
        pending.append("EPC Rating")
    else:
        validated.append("EPC Rating")
        epc_val = _epc_value(epc)
        if epc_val is None:
            issues.append("Unrecognized EPC rating")
        else:
            if epc_val < _epc_value(EPC_MIN_PASS):
                issues.append(f"EPC below preferred threshold: {epc}")
                # Typically not hard fail unless internal policy requires

    # Optional signals
    if _truthy(s.get("ex_local_authority")):
        issues.append("Ex-local authority property - additional review required")
    if _truthy(s.get("high_rise")):
        issues.append("High-rise property - additional review required")

    return state


def validate_avm(state: Agent6State) -> Agent6State:
    s = state["scope"]
    issues = state["issues"]
    exceptions = state["policy_exceptions"]
    validated = state["validated_fields"]
    pending = state["pending_info"]

    avm_value = s.get("avm_value")
    avm_conf = s.get("avm_confidence")
    declared_value = s.get("property_value")

    if avm_value is None:
        pending.append("AVM Value")
    else:
        validated.append("AVM Value")

    if avm_conf is None:
        pending.append("AVM Confidence")
    else:
        validated.append("AVM Confidence")
        conf_letter = str(avm_conf).strip().upper()
        if conf_letter not in AVM_CONFIDENCE_ACCEPT and conf_letter not in AVM_CONFIDENCE_WARN:
            issues.append(f"Low AVM confidence: {avm_conf}")

    diff_pct = None
    if avm_value is not None and declared_value is not None and declared_value > 0:
        diff_pct = abs(avm_value - declared_value) / declared_value
        state["avm_diff_pct"] = round(diff_pct, 4)
        validated.append("AVM vs Declared Value")
        if diff_pct > AVM_TOLERANCE_PCT:
            issues.append(f"AVM differs from declared value by {round(diff_pct*100,2)}% (> {int(AVM_TOLERANCE_PCT*100)}%)")
            # May trigger physical valuation request
    else:
        if avm_value is None or declared_value is None:
            pending.append("AVM comparison")

    return state


def assess_property_risk(state: Agent6State) -> Agent6State:
    s = state["scope"]
    issues = state["issues"]

    risk_text = (s.get("property_risk") or "").strip().lower()
    if risk_text:
        if risk_text == "high":
            issues.append("High property risk from AVM/provider")
        elif risk_text == "medium":
            issues.append("Medium property risk from AVM/provider")
        # low -> no issue

    return state


def validate_lending_policies(state: Agent6State) -> Agent6State:
    s = state["scope"]
    issues = state["issues"]
    exceptions = state["policy_exceptions"]
    validated = state["validated_fields"]
    pending = state["pending_info"]

    loan_amount = s.get("loan_amount")
    prop_value = s.get("property_value") or s.get("purchase_price")
    deposit = s.get("deposit")
    ltv_reported = s.get("ltv_reported")

    # LTV calc
    ltv_calc = None
    if loan_amount is not None and prop_value is not None and prop_value > 0:
        ltv_calc = loan_amount / prop_value
        state["ltv_calc"] = round(ltv_calc, 4)
        validated.append("LTV (recalculated)")
        if ltv_calc > MAX_LTV + 0.01:
            issues.append(f"LTV exceeds max policy: {round(ltv_calc*100,2)}% > {int(MAX_LTV*100)}%")
            exceptions.append("LTV policy breach")
    else:
        pending.append("LTV inputs")

    # Deposit ratio
    dep_ratio = None
    if deposit is not None and prop_value not in (None, 0):
        dep_ratio = deposit / prop_value
        state["deposit_ratio_calc"] = round(dep_ratio, 4)
        validated.append("Deposit")
        if dep_ratio < (MIN_DEPOSIT_RATIO - 0.01):
            issues.append(f"Deposit ratio below policy: {round(dep_ratio*100,2)}% < {int(MIN_DEPOSIT_RATIO*100)}%")
            exceptions.append("Deposit policy breach")

    return state


def generate_recommendation(state: Agent6State) -> Agent6State:
    s = state["scope"]
    issues = state["issues"]
    exceptions = state["policy_exceptions"]

    # Default recommendation logic
    if len(exceptions) > 0:
        rec = "Decline security"
    elif any("AVM differs" in i for i in issues) or s.get("avm_value") is None:
        # Large AVM deviation or missing AVM -> request physical valuation
        rec = "Request physical valuation"
    elif any("Medium property risk" in i for i in issues) or any("Ex-local authority" in i for i in issues) or any("High-rise" in i for i in issues):
        rec = "Refer to property specialist"
    else:
        conf = (s.get("avm_confidence") or "").strip().upper()
        if conf in AVM_CONFIDENCE_ACCEPT:
            rec = "Accept AVM"
        else:
            rec = "Refer to property specialist"

    state["ai_recommendation"] = rec  # type: ignore
    return state


def compare_system_decision(state: Agent6State) -> Agent6State:
    s = state["scope"]
    ai = state.get("ai_recommendation")
    sys_val = s.get("system_valuation_decision")
    sys_avm = s.get("system_avm_acceptance")

    state["system_valuation_decision"] = sys_val
    state["system_avm_acceptance"] = sys_avm

    # Simple disagreement flag
    if ai and sys_avm:
        ai_norm = str(ai).strip().lower()
        sys_norm = str(sys_avm).strip().lower()
        accept_words = {"accept avm", "accepted", "accept"}
        decline_words = {"decline security", "decline", "rejected"}
        refer_words = {"request physical valuation", "refer", "refer to property specialist"}

        def bucket(x: str) -> str:
            if x in accept_words:
                return "accept"
            if x in refer_words:
                return "refer"
            if x in decline_words:
                return "decline"
            return x

        if bucket(ai_norm) != bucket(sys_norm):
            state["issues"].append("AI property recommendation differs from system AVM acceptance")

    return state


def score_and_decide(state: Agent6State) -> Agent6State:
    issues = state.get("issues", [])
    exceptions = state.get("policy_exceptions", [])
    pending = state.get("pending_info", [])

    score = 1.0
    score -= min(len(issues) * ISSUE_PENALTY, MAX_ISSUE_PENALTY)
    score -= min(len(exceptions) * EXCEPTION_PENALTY, MAX_EXCEPTION_PENALTY)
    score = max(0.0, min(1.0, score))

    confidence = score - (0.05 * len(pending))
    confidence = max(0.0, min(1.0, confidence))

    # Determine risk rating (simple heuristic)
    if len(exceptions) > 0:
        risk = "High"
    elif any("Medium property risk" in i for i in issues) or any("AVM differs" in i for i in issues):
        risk = "Medium"
    else:
        risk = "Low"
    state["risk_rating"] = risk  # type: ignore

    # Final status
    critical_pending = {"Property Address", "Property Value", "Property Type", "Construction Type", "AVM Value", "AVM Confidence"}
    if any(p in critical_pending for p in pending):
        status = "PENDING_INFORMATION"
        summary = "Missing key property or AVM data; cannot finalize property assessment."
    elif len(exceptions) > 0:
        status = "FAIL"
        summary = "Property not acceptable due to lending policy breaches."
    elif any("differs" in i.lower() for i in issues) or "Medium" in risk:
        status = "WARNING"
        summary = "AVM confidence or valuation difference indicates review is needed."
    else:
        status = "PASS"
        summary = "Property satisfies lending policy and AVM is acceptable."

    state["score"] = round(score, 4)
    state["confidence"] = round(confidence, 4)
    state["status"] = status
    state["summary"] = summary
    return state


def build_report(state: Agent6State) -> Agent6State:
    s = state["scope"]

    report = {
        "property_summary": {
            "address": s.get("address"),
            "property_type": s.get("property_type"),
            "construction": s.get("construction"),
            "tenure": s.get("tenure"),
            "epc": s.get("epc"),
            "year_built": s.get("year_built"),
            "bedrooms": s.get("bedrooms"),
            "property_value": s.get("property_value"),
            "purchase_price": s.get("purchase_price"),
        },
        "valuation_analysis": {
            "avm_value": s.get("avm_value"),
            "avm_confidence": s.get("avm_confidence"),
            "avm_provider": s.get("avm_provider"),
            "avm_diff_pct": state.get("avm_diff_pct"),
            "physical_valuation": s.get("physical_valuation"),
        },
        "ltv_validation": {
            "loan_amount": s.get("loan_amount"),
            "ltv_reported": s.get("ltv_reported"),
            "ltv_calculated": state.get("ltv_calc"),
            "deposit_ratio": state.get("deposit_ratio_calc"),
        },
        "property_risk_analysis": {
            "property_risk": s.get("property_risk"),
            "ex_local_authority": s.get("ex_local_authority"),
            "high_rise": s.get("high_rise"),
            "risk_rating": state.get("risk_rating"),
        },
        "policy_exceptions": state.get("policy_exceptions", []),
        "system": {
            "valuation_decision": state.get("system_valuation_decision"),
            "avm_acceptance": state.get("system_avm_acceptance"),
        },
        "ai_recommendation": state.get("ai_recommendation"),
    }

    state["property_report"] = report
    return state


# ---------------------------
# Agent class + Router
# ---------------------------

class PropertyValuationAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("property-valuation")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=Agent6Output, summary="Run Property & Valuation Assessment Agent")
        async def run(payload: Agent6Input) -> Agent6Output:
            package = payload.structured_package
            if not isinstance(package, dict):
                raise HTTPException(status_code=400, detail="structured_package must be an object")

            out: Agent6State = self.graph.invoke({"package": package})

            response = Agent6Output(
                application_id=package.get("application_id"),
                status=out["status"],  # type: ignore
                score=out["score"],  # type: ignore
                confidence_score=round(out["confidence"] * 100.0, 2),  # percentage-style
                issues=out.get("issues", []),  # type: ignore
                policy_exceptions=out.get("policy_exceptions", []),  # type: ignore
                summary=out.get("summary", ""),  # type: ignore
                validated_fields=out.get("validated_fields", []),  # type: ignore
                property_assessment_report=out.get("property_report", {}),  # type: ignore
            )

            # Persist result to Chroma (best-effort)
            try:
                payload_to_store = response.model_dump() if hasattr(response, "model_dump") else response.dict()
                upsert_agent_result(
                    application_id=response.application_id or "unknown",
                    agent_name="property-valuation",
                    result=payload_to_store,
                )
            except Exception:
                pass

            return response

    def _build_graph(self):
        g = StateGraph(Agent6State)
        g.add_node("extract_scope", extract_scope)
        g.add_node("validate_property_info", validate_property_info)
        g.add_node("validate_avm", validate_avm)
        g.add_node("assess_property_risk", assess_property_risk)
        g.add_node("validate_lending_policies", validate_lending_policies)
        g.add_node("generate_recommendation", generate_recommendation)
        g.add_node("compare_system_decision", compare_system_decision)
        g.add_node("score_and_decide", score_and_decide)
        g.add_node("build_report", build_report)

        g.set_entry_point("extract_scope")
        g.add_edge("extract_scope", "validate_property_info")
        g.add_edge("validate_property_info", "validate_avm")
        g.add_edge("validate_avm", "assess_property_risk")
        g.add_edge("assess_property_risk", "validate_lending_policies")
        g.add_edge("validate_lending_policies", "generate_recommendation")
        g.add_edge("generate_recommendation", "compare_system_decision")
        g.add_edge("compare_system_decision", "score_and_decide")
        g.add_edge("score_and_decide", "build_report")
        g.add_edge("build_report", END)

        return g.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = PropertyValuationAgent()
router = agent.get_router()