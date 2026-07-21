from typing import Any, Dict, List, Literal, Optional, TypedDict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from agents.base_agent import AgentBase
from services.chroma_service import list_agent_results_for_application, upsert_agent_result


# ---------------------------
# Configuration
# ---------------------------

REQUIRED_AGENTS = [
    "eligibility-routing",
    "product-esis",
    "affordability-financial",
    "credit-risk",
    "property-valuation",
    "document-intelligence",
    "compliance-policy",
]

# Risk keywords to detect elevated fraud/compliance/document risk
FRAUD_KEYWORDS = {"fraud", "cifas", "sanctions", "pep", "authenticity", "altered", "validity failure"}
COMPLIANCE_CRITICAL_WORDS = {"policy breach", "not acceptable", "critical"}

# Risk ranking
RISK_ORDER = {"Low": 1, "Medium": 2, "High": 3}
RISK_LABELS = ["Low", "Medium", "High"]

# Scoring contributions (deductions from 1.0)
RISK_SCORE_PENALTY = {"Low": 0.0, "Medium": 0.2, "High": 0.4, "Pending": 0.3}
MISSING_AGENT_PENALTY = 0.07
ISSUE_PENALTY = 0.02
EXCEPTION_PENALTY = 0.04
MAX_TOTAL_PENALTY = 0.8


# ---------------------------
# I/O Models
# ---------------------------

class Agent9Input(BaseModel):
    application_id: str = Field(..., description="Application ID to read agent results from ChromaDB")


class Agent9Output(BaseModel):
    application_id: str
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    risk_score: float
    confidence_score: float
    overall_risk: Literal["Low", "Medium", "High"]
    domain_risks: Dict[str, Literal["Low", "Medium", "High"]]
    decision_comparison: Dict[str, Optional[str]]
    ai_decision: Literal["Approve", "Refer", "Decline"]
    decision_rationale: str
    agent_results_used: List[str]
    agent_name: str = "decision-validation"


# ---------------------------
# State
# ---------------------------

class Agent9State(TypedDict, total=False):
    application_id: str
    agent_results: Dict[str, Dict[str, Any]]
    missing_agents: List[str]
    domain_risks: Dict[str, str]
    overall_risk: str
    ai_decision: str
    decision_rationale: str
    system_decision: Optional[str]
    underwriter_decision: Optional[str]
    dip_decision: Optional[str]
    score: float
    confidence: float
    status: str
    used_agents: List[str]


# ---------------------------
# Helpers
# ---------------------------

def _lower(x: Any) -> str:
    return "" if x is None else str(x).strip().lower()


def _risk_from_status(status: Optional[str]) -> str:
    s = _lower(status)
    if s == "fail":
        return "High"
    if s == "warning":
        return "Medium"
    if s == "pass":
        return "Low"
    if s == "pending_information":
        return "Medium"
    return "Medium"


def _max_risk(a: str, b: str) -> str:
    return a if RISK_ORDER.get(a, 1) >= RISK_ORDER.get(b, 1) else b


def _pick_overall(domain_risks: Dict[str, str]) -> str:
    overall = "Low"
    for v in domain_risks.values():
        overall = _max_risk(overall, v)
    return overall


def _has_keywords(items: List[str], keywords: set[str]) -> bool:
    for i in items or []:
        t = _lower(i)
        if any(k in t for k in keywords):
            return True
    return False


# ---------------------------
# Graph nodes
# ---------------------------

def collect_results(state: Agent9State) -> Agent9State:
    app_id = state["application_id"]
    results = list_agent_results_for_application(app_id)
    state["agent_results"] = results
    state["missing_agents"] = [a for a in REQUIRED_AGENTS if a not in results]
    state["used_agents"] = [a for a in REQUIRED_AGENTS if a in results]
    return state


def calculate_domain_risks(state: Agent9State) -> Agent9State:
    res = state["agent_results"]

    # Initialize as Low, will escalate based on findings
    domain = {
        "Credit Risk": "Low",
        "Financial Risk": "Low",
        "Property Risk": "Low",
        "Compliance Risk": "Low",
        "Fraud Risk": "Low",
    }

    # Credit Risk from credit-risk agent
    cr = res.get("credit-risk")
    if cr:
        domain["Credit Risk"] = _risk_from_status(cr.get("status"))
        # Escalate if credit score below threshold or explicit issues
        if _has_keywords(cr.get("issues", []), {"credit score below", "ccj", "default", "bankruptcy", "iva"}):
            domain["Credit Risk"] = _max_risk(domain["Credit Risk"], "High")

    # Financial Risk from affordability-financial
    af = res.get("affordability-financial")
    if af:
        domain["Financial Risk"] = _risk_from_status(af.get("status"))
        if _has_keywords(af.get("issues", []), {"negative", "insufficient", "stress test failed", "dti exceeds", "lti exceeds"}):
            domain["Financial Risk"] = _max_risk(domain["Financial Risk"], "High")

    # Property Risk from property-valuation
    pv = res.get("property-valuation")
    if pv:
        domain["Property Risk"] = _risk_from_status(pv.get("status"))
        if _has_keywords(pv.get("issues", []), {"avm differs", "non-standard construction", "tenure policy breach", "high property risk"}):
            domain["Property Risk"] = _max_risk(domain["Property Risk"], "High")

    # Compliance Risk from compliance-policy
    cp = res.get("compliance-policy")
    if cp:
        domain["Compliance Risk"] = _risk_from_status(cp.get("status"))
        if _has_keywords(
            [cp.get("summary", "")] + [e.get("message", "") for e in cp.get("policy_exception_register", [])],
            COMPLIANCE_CRITICAL_WORDS,
        ):
            domain["Compliance Risk"] = _max_risk(domain["Compliance Risk"], "High")

    # Fraud Risk from credit-risk and document-intelligence
    di = res.get("document-intelligence")
    fraud_high = False
    if cr and _has_keywords(cr.get("issues", []) + cr.get("policy_exceptions", []), FRAUD_KEYWORDS):
        fraud_high = True
    if di and _has_keywords(di.get("issues", []) + di.get("policy_exceptions", []), FRAUD_KEYWORDS):
        fraud_high = True
    if fraud_high:
        domain["Fraud Risk"] = "High"
    else:
        # If any fraud indicators pending, treat Medium
        pending_fraud = False
        if cr and "pending" in _lower(cr.get("status")):
            pending_fraud = True
        if di and "pending" in _lower(di.get("status")):
            pending_fraud = True
        if pending_fraud:
            domain["Fraud Risk"] = "Medium"

    state["domain_risks"] = domain
    state["overall_risk"] = _pick_overall(domain)
    return state


def compare_decisions(state: Agent9State) -> Agent9State:
    res = state["agent_results"]

    # Use credit-risk system_credit_decision and dip_credit_result if available
    cr = res.get("credit-risk") or {}
    system_decision = cr.get("credit_assessment_report", {}).get("system", {}).get("system_credit_decision")
    if system_decision is None:
        system_decision = cr.get("system_credit_decision")

    dip_decision = cr.get("credit_assessment_report", {}).get("system", {}).get("dip_credit_result")
    if dip_decision is None:
        dip_decision = cr.get("dip_credit_result")

    # Underwriter (manual) decision may not be present in agent results; set to None if unavailable
    underwriter_decision = None

    state["system_decision"] = system_decision
    state["dip_decision"] = dip_decision
    state["underwriter_decision"] = underwriter_decision
    return state


def generate_ai_decision(state: Agent9State) -> Agent9State:
    domain = state["domain_risks"]
    missing = state.get("missing_agents", [])
    res = state["agent_results"]

    # If mandatory validations are missing or compliance is pending -> PENDING_INFORMATION
    compliance_res = res.get("compliance-policy")
    compliance_status = _lower(compliance_res.get("status")) if compliance_res else "pending_information"

    if missing or compliance_status == "pending_information":
        ai = "Refer"
        status = "PENDING_INFORMATION"
    else:
        # Decide based on risks
        if domain["Fraud Risk"] == "High" or domain["Compliance Risk"] == "High":
            ai = "Decline"
            status = "FAIL"
        elif state["overall_risk"] == "High":
            ai = "Decline"
            status = "FAIL"
        elif state["overall_risk"] == "Medium":
            ai = "Refer"
            status = "WARNING"
        else:
            ai = "Approve"
            status = "PASS"

    # Build rationale
    reasons: List[str] = []
    for k, v in domain.items():
        if v != "Low":
            reasons.append(f"{k} = {v}")
    if not reasons:
        reasons.append("All domain risks low")

    if missing:
        reasons.append(f"Missing validations: {', '.join(missing)}")

    state["ai_decision"] = ai
    state["status"] = status
    state["decision_rationale"] = "; ".join(reasons)
    return state


def score_and_confidence(state: Agent9State) -> Agent9State:
    domain = state["domain_risks"]
    res = state["agent_results"]
    missing = state.get("missing_agents", [])

    score = 1.0

    # Penalize per-domain risk
    for v in domain.values():
        score -= RISK_SCORE_PENALTY.get(v, 0.0)

    # Penalize missing agents
    score -= min(len(missing) * MISSING_AGENT_PENALTY, 0.4)

    # Penalize issues/exceptions count lightly
    total_issues = 0
    total_exceptions = 0
    for doc in res.values():
        total_issues += len(doc.get("issues", []) or [])
        total_exceptions += len(doc.get("policy_exceptions", []) or [])
    score -= min(total_issues * ISSUE_PENALTY + total_exceptions * EXCEPTION_PENALTY, MAX_TOTAL_PENALTY)

    score = max(0.0, min(1.0, score))
    # Confidence: derived from score and completeness
    completeness = len([a for a in REQUIRED_AGENTS if a in res]) / len(REQUIRED_AGENTS)
    confidence = max(0.0, min(1.0, (0.6 * score + 0.4 * completeness)))

    state["score"] = round(score, 4)
    state["confidence"] = round(confidence, 4)
    return state


def build_output(state: Agent9State) -> Agent9State:
    return state


# ---------------------------
# Agent class + Router
# ---------------------------

class DecisionValidationAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("decision-validation")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=Agent9Output, summary="Run Decision Validation & Risk Assessment Agent")
        async def run(payload: Agent9Input) -> Agent9Output:
            application_id = payload.application_id
            if not application_id:
                raise HTTPException(status_code=400, detail="application_id is required")

            out: Agent9State = self.graph.invoke({"application_id": application_id})

            resp = Agent9Output(
                application_id=application_id,
                status=out["status"],  # type: ignore
                risk_score=out["score"],  # type: ignore
                confidence_score=round(out["confidence"] * 100.0, 2),  # percentage
                overall_risk=out["overall_risk"],  # type: ignore
                domain_risks=out["domain_risks"],  # type: ignore
                decision_comparison={
                    "system": out.get("system_decision"),
                    "underwriter": out.get("underwriter_decision"),
                    "dip": out.get("dip_decision"),
                },
                ai_decision=out["ai_decision"],  # type: ignore
                decision_rationale=out["decision_rationale"],  # type: ignore
                agent_results_used=out.get("used_agents", []),
            )

            # Persist to Chroma (best-effort)
            try:
                payload_to_store = resp.model_dump() if hasattr(resp, "model_dump") else resp.dict()
                upsert_agent_result(
                    application_id=resp.application_id,
                    agent_name="decision-validation",
                    result=payload_to_store,
                )
            except Exception:
                pass

            return resp

    def _build_graph(self):
        g = StateGraph(Agent9State)
        g.add_node("collect_results", collect_results)
        g.add_node("calculate_domain_risks", calculate_domain_risks)
        g.add_node("compare_decisions", compare_decisions)
        g.add_node("generate_ai_decision", generate_ai_decision)
        g.add_node("score_and_confidence", score_and_confidence)
        g.add_node("build_output", build_output)

        g.set_entry_point("collect_results")
        g.add_edge("collect_results", "calculate_domain_risks")
        g.add_edge("calculate_domain_risks", "compare_decisions")
        g.add_edge("compare_decisions", "generate_ai_decision")
        g.add_edge("generate_ai_decision", "score_and_confidence")
        g.add_edge("score_and_confidence", "build_output")
        g.add_edge("build_output", END)
        return g.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = DecisionValidationAgent()
router = agent.get_router()