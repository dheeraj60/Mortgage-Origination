from typing import Any, Dict, List, Literal, Optional, TypedDict, Tuple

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
    "decision-validation",
]

# Severity classification (same core logic as compliance agent, extended)
CRITICAL_KEYWORDS = {
    "fraud",
    "sanctions",
    "pep",
    "bankruptcy",
    "decline",
    "authenticity failure",
    "document validity failure",
    "policy breach",
    "not acceptable",
    "critical",
    "stress test failed",
}

HIGH_KEYWORDS = {
    "missing",
    "pending",
    "lti exceeds",
    "dti exceeds",
    "avm differs",
    "expired",
    "altered",
    "non-standard construction",
    "tenure policy breach",
}

MEDIUM_KEYWORDS = {
    "warning",
    "review",
    "borderline",
    "low confidence",
    "mismatch",
    "better product",
    "nearing expiry",
}

RISK_ORDER = {"Low": 1, "Medium": 2, "High": 3}


# ---------------------------
# I/O Models
# ---------------------------

class Agent10Input(BaseModel):
    application_id: str = Field(..., description="Application ID to compile the Assurance Report for")
    manual_decision: Optional[str] = Field(
        default=None,
        description="Optional manual underwriter decision to include in comparison"
    )


class Agent10Output(BaseModel):
    application_id: str
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    executive_summary: str
    application_health_score: float
    validation_score: float
    overall_risk: Literal["Low", "Medium", "High"]
    ai_confidence: float
    validation_summary: Dict[str, Any]
    policy_exception_register: List[Dict[str, Any]]
    decision_comparison: Dict[str, Optional[str]]
    recommended_actions: List[str]
    audit_trail: Dict[str, Any]
    agent_results_used: List[str]
    agent_name: str = "recommendation-explainability"


# ---------------------------
# State
# ---------------------------

class Agent10State(TypedDict, total=False):
    application_id: str
    manual_decision: Optional[str]

    # Collected results
    agent_results: Dict[str, Dict[str, Any]]
    missing_agents: List[str]
    used_agents: List[str]

    # Consolidation
    findings: List[Dict[str, Any]]  # merged issues + policy_exceptions with source, severity, category
    grouped_by_severity: Dict[str, List[Dict[str, Any]]]
    grouped_by_category: Dict[str, List[Dict[str, Any]]]

    # Scores
    application_health_score: float
    validation_score: float

    # Risks & decisions
    domain_risks: Dict[str, str]
    overall_risk: Literal["Low", "Medium", "High"]
    ai_decision: Optional[str]
    system_decision: Optional[str]
    underwriter_decision: Optional[str]
    dip_decision: Optional[str]

    # Output
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    executive_summary: str
    validation_summary: Dict[str, Any]
    policy_exception_register: List[Dict[str, Any]]
    decision_comparison: Dict[str, Optional[str]]
    recommended_actions: List[str]
    audit_trail: Dict[str, Any]


# ---------------------------
# Helpers
# ---------------------------

def _lower(x: Any) -> str:
    return "" if x is None else str(x).strip().lower()


def _classify_severity(message: str, source_status: str, is_policy_exception: bool) -> str:
    text = _lower(message)

    if source_status.upper() == "FAIL":
        return "Critical"

    if is_policy_exception:
        if any(k in text for k in CRITICAL_KEYWORDS):
            return "Critical"
        return "High"

    if any(k in text for k in CRITICAL_KEYWORDS):
        return "Critical"
    if any(k in text for k in HIGH_KEYWORDS):
        return "High"
    if any(k in text for k in MEDIUM_KEYWORDS):
        return "Medium"

    return "Low"


def _category_from_agent(agent_name: str) -> str:
    mapping = {
        "eligibility-routing": "Eligibility & Routing",
        "product-esis": "Product & ESIS",
        "affordability-financial": "Affordability & Financial",
        "credit-risk": "Credit Risk",
        "property-valuation": "Property & Valuation",
        "document-intelligence": "Documents & Evidence",
        "compliance-policy": "Compliance",
        "decision-validation": "Decision Validation",
    }
    return mapping.get(agent_name, "General")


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


def _derive_domain_risks(results: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    domain = {
        "Credit Risk": "Low",
        "Financial Risk": "Low",
        "Property Risk": "Low",
        "Compliance Risk": "Low",
        "Fraud Risk": "Low",
    }

    # Base on agent statuses
    cr = results.get("credit-risk")
    if cr:
        domain["Credit Risk"] = _risk_from_status(cr.get("status"))
        if any("ccj" in _lower(i) or "default" in _lower(i) or "bankruptcy" in _lower(i) or "iva" in _lower(i) for i in cr.get("issues", []) or []):
            domain["Credit Risk"] = _max_risk(domain["Credit Risk"], "High")

    af = results.get("affordability-financial")
    if af:
        domain["Financial Risk"] = _risk_from_status(af.get("status"))
        if any("negative" in _lower(i) or "insufficient" in _lower(i) or "stress" in _lower(i) for i in af.get("issues", []) or []):
            domain["Financial Risk"] = _max_risk(domain["Financial Risk"], "High")

    pv = results.get("property-valuation")
    if pv:
        domain["Property Risk"] = _risk_from_status(pv.get("status"))
        if any("avm differs" in _lower(i) or "non-standard" in _lower(i) for i in pv.get("issues", []) or []):
            domain["Property Risk"] = _max_risk(domain["Property Risk"], "High")

    cp = results.get("compliance-policy")
    if cp:
        domain["Compliance Risk"] = _risk_from_status(cp.get("status"))
        if any(k in _lower(cp.get("summary")) for k in CRITICAL_KEYWORDS):
            domain["Compliance Risk"] = _max_risk(domain["Compliance Risk"], "High")

    # Fraud risk from credit-risk + document-intelligence
    di = results.get("document-intelligence")
    fraud_high = False
    if cr and any(k in _lower(" ".join((cr.get("issues") or []) + (cr.get("policy_exceptions") or []))) for k in {"fraud", "cifas", "sanctions", "pep"}):
        fraud_high = True
    if di and any(k in _lower(" ".join((di.get("issues") or []) + (di.get("policy_exceptions") or []))) for k in {"fraud", "cifas", "sanctions", "pep"}):
        fraud_high = True
    if fraud_high:
        domain["Fraud Risk"] = "High"

    return domain


def _overall_risk(domain: Dict[str, str]) -> str:
    r = "Low"
    for v in domain.values():
        r = _max_risk(r, v)
    return r


def _ai_to_status(ai: Optional[str], missing_agents: List[str]) -> Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]:
    if missing_agents:
        return "PENDING_INFORMATION"
    if ai is None:
        return "PENDING_INFORMATION"
    ai_l = _lower(ai)
    if ai_l.startswith("approve"):
        return "PASS"
    if ai_l.startswith("refer"):
        return "WARNING"
    if ai_l.startswith("decline"):
        return "FAIL"
    return "WARNING"


# ---------------------------
# Graph nodes
# ---------------------------

def collect_results(state: Agent10State) -> Agent10State:
    app_id = state["application_id"]
    res = list_agent_results_for_application(app_id)
    state["agent_results"] = res
    state["missing_agents"] = [a for a in REQUIRED_AGENTS if a not in res]
    state["used_agents"] = [a for a in REQUIRED_AGENTS if a in res]

    # Pull decisions from decision-validation if present
    dv = res.get("decision-validation", {})
    state["ai_decision"] = dv.get("ai_decision")
    comp = dv.get("decision_comparison", {}) or {}
    state["system_decision"] = comp.get("system")
    state["dip_decision"] = comp.get("dip")

    # Optional manual decision (from request) overrides None
    if state.get("manual_decision"):
        state["underwriter_decision"] = state["manual_decision"]
    else:
        state["underwriter_decision"] = comp.get("underwriter")  # may be None

    return state


def consolidate_findings(state: Agent10State) -> Agent10State:
    res = state["agent_results"]
    findings: List[Dict[str, Any]] = []
    by_sev: Dict[str, List[Dict[str, Any]]] = {"Critical": [], "High": [], "Medium": [], "Low": []}
    by_cat: Dict[str, List[Dict[str, Any]]] = {}

    for agent_name in REQUIRED_AGENTS:
        doc = res.get(agent_name)
        if not doc:
            continue
        status = str(doc.get("status", "WARNING"))

        # Issues
        for msg in (doc.get("issues") or []):
            sev = _classify_severity(str(msg), status, is_policy_exception=False)
            item = {
                "source_agent": agent_name,
                "type": "issue",
                "message": msg,
                "severity": sev,
                "category": _category_from_agent(agent_name),
            }
            findings.append(item)
            by_sev.setdefault(sev, []).append(item)
            by_cat.setdefault(item["category"], []).append(item)

        # Policy exceptions
        for msg in (doc.get("policy_exceptions") or []):
            sev = _classify_severity(str(msg), status, is_policy_exception=True)
            item = {
                "source_agent": agent_name,
                "type": "policy_exception",
                "message": msg,
                "severity": sev,
                "category": _category_from_agent(agent_name),
            }
            findings.append(item)
            by_sev.setdefault(sev, []).append(item)
            by_cat.setdefault(item["category"], []).append(item)

    state["findings"] = findings
    state["grouped_by_severity"] = by_sev
    state["grouped_by_category"] = by_cat
    return state


def compute_scores(state: Agent10State) -> Agent10State:
    res = state["agent_results"]
    missing = state.get("missing_agents", [])

    # Application Health Score: 1.0 minus penalties
    score = 1.0
    issue_count = sum(len(doc.get("issues", []) or []) for doc in res.values())
    exc_count = sum(len(doc.get("policy_exceptions", []) or []) for doc in res.values())

    score -= min(issue_count * 0.02 + exc_count * 0.04, 0.6)
    score -= min(len(missing) * 0.05, 0.3)
    score = max(0.0, min(1.0, score))
    state["application_health_score"] = round(score, 4)

    # Validation Score: approximate via validated_fields and status weighting
    weight = {"PASS": 1.0, "WARNING": 0.8, "FAIL": 0.5, "PENDING_INFORMATION": 0.3}
    total_rules = 0
    passed_equiv = 0.0
    for doc in res.values():
        vfields = len(doc.get("validated_fields", []) or [])
        total_rules += vfields
        status = str(doc.get("status", "WARNING")).upper()
        passed_equiv += vfields * weight.get(status, 0.7)

    validation_score = 0.0 if total_rules == 0 else passed_equiv / total_rules
    state["validation_score"] = round(validation_score, 4)
    return state


def derive_risks_and_status(state: Agent10State) -> Agent10State:
    res = state["agent_results"]
    domain = _derive_domain_risks(res)
    state["domain_risks"] = domain
    state["overall_risk"] = _overall_risk(domain)

    # AI Confidence (0-1) derived from health score and completeness
    completeness = len(state.get("used_agents", [])) / len(REQUIRED_AGENTS) if REQUIRED_AGENTS else 0
    ai_conf = max(0.0, min(1.0, 0.6 * state["application_health_score"] + 0.4 * completeness))
    # Map AI decision to status (or pending if missing agents)
    status = _ai_to_status(state.get("ai_decision"), state.get("missing_agents", []))

    state["ai_confidence"] = round(ai_conf, 4)
    state["status"] = status
    return state


def generate_summary_and_recommendations(state: Agent10State) -> Agent10State:
    sev = state.get("grouped_by_severity", {})
    missing = state.get("missing_agents", [])
    domain = state.get("domain_risks", {})
    overall = state.get("overall_risk", "Medium")
    ai_decision = state.get("ai_decision")

    # Executive summary
    highlights = []
    if sev.get("Critical"):
        highlights.append(f"{len(sev['Critical'])} critical findings")
    if sev.get("High"):
        highlights.append(f"{len(sev['High'])} high-severity issues")
    if missing:
        highlights.append(f"{len(missing)} validations outstanding")
    if not highlights:
        highlights.append("No outstanding critical/high issues")

    exec_summary = (
        f"Overall risk is {overall}. "
        f"Key highlights: {', '.join(highlights)}. "
        f"AI decision: {ai_decision or 'N/A'}."
    )

    # Recommendations
    recs: List[str] = []
    if sev.get("Critical"):
        recs.append("Senior underwriter review")
        recs.append("Decline") if any(i["type"] == "policy_exception" for i in sev["Critical"]) else recs.append("Refer")
    if sev.get("High"):
        # Property-related high issue
        if any(i for i in sev["High"] if i["category"] == "Property & Valuation" and "avm" in _lower(i["message"])):
            recs.append("Physical valuation")
        # Documents-related high issue
        if any(i for i in sev["High"] if i["category"] == "Documents & Evidence"):
            recs.append("Request additional documents")
        recs.append("Refer")
    if not sev.get("Critical") and not sev.get("High"):
        if overall == "Low":
            recs.append("Approve")
        elif overall == "Medium":
            recs.append("Refer")
        else:
            recs.append("Decline")

    # De-duplicate while preserving order
    seen = set()
    dedup_recs = []
    for r in recs:
        rl = r.lower()
        if rl not in seen:
            seen.add(rl)
            dedup_recs.append(r)

    state["executive_summary"] = exec_summary
    state["recommended_actions"] = dedup_recs or ["Refer"]
    return state


def build_validation_summary(state: Agent10State) -> Agent10State:
    res = state["agent_results"]

    total_rules = 0
    passed_rules = 0.0
    warnings = 0
    failures = 0
    weight = {"PASS": 1.0, "WARNING": 0.8, "FAIL": 0.5, "PENDING_INFORMATION": 0.3}

    for doc in res.values():
        vfields = len(doc.get("validated_fields", []) or [])
        total_rules += vfields
        status = str(doc.get("status", "WARNING")).upper()
        passed_rules += vfields * weight.get(status, 0.7)

        if status == "WARNING":
            warnings += 1
        elif status == "FAIL":
            failures += 1

    vs = {
        "total_rules_evaluated": total_rules,
        "rules_passed_equivalent": round(passed_rules, 2),
        "warnings": warnings,
        "failures": failures,
    }
    state["validation_summary"] = vs
    return state


def build_register_and_audit(state: Agent10State) -> Agent10State:
    findings = state.get("findings", [])
    # Sort by severity order
    sev_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    register = sorted(findings, key=lambda x: sev_order.get(x.get("severity", "Low"), 4))

    # Audit trail per agent
    res = state["agent_results"]
    trail: Dict[str, Any] = {}
    for name, doc in res.items():
        trail[name] = {
            "status": doc.get("status"),
            "score": doc.get("score"),
            "confidence_score": doc.get("confidence_score"),
            "summary": doc.get("summary"),
            "issues": doc.get("issues", []),
            "policy_exceptions": doc.get("policy_exceptions", []),
            "validated_fields": doc.get("validated_fields", []),
            # include main domain reports if present
            "report": doc.get("eligibility_report")
                      or doc.get("routing_validation_report")
                      or doc.get("product_validation_report")
                      or doc.get("esis_validation_report")
                      or doc.get("affordability_report")
                      or doc.get("credit_assessment_report")
                      or doc.get("property_assessment_report")
                      or doc.get("document_verification_report")
                      or doc.get("compliance_summary")
                      or {},
        }

    state["policy_exception_register"] = register
    state["audit_trail"] = trail
    return state


def finalize_output(state: Agent10State) -> Agent10State:
    return state


# ---------------------------
# Agent class + Router
# ---------------------------

class RecommendationExplainabilityAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("recommendation-explainability")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=Agent10Output, summary="Run Recommendation & Explainability Agent")
        async def run(payload: Agent10Input) -> Agent10Output:
            if not payload.application_id:
                raise HTTPException(status_code=400, detail="application_id is required")

            out: Agent10State = self.graph.invoke(
                {"application_id": payload.application_id, "manual_decision": payload.manual_decision}
            )

            resp = Agent10Output(
                application_id=payload.application_id,
                status=out["status"],  # type: ignore
                executive_summary=out["executive_summary"],  # type: ignore
                application_health_score=out["application_health_score"],  # type: ignore
                validation_score=out["validation_score"],  # type: ignore
                overall_risk=out["overall_risk"],  # type: ignore
                ai_confidence=round(out.get("ai_confidence", 0.0) * 100.0, 2),  # percentage style
                validation_summary=out["validation_summary"],  # type: ignore
                policy_exception_register=out["policy_exception_register"],  # type: ignore
                decision_comparison={
                    "system": out.get("system_decision"),
                    "underwriter": out.get("underwriter_decision"),
                    "dip": out.get("dip_decision"),
                    "ai": out.get("ai_decision"),
                },
                recommended_actions=out["recommended_actions"],  # type: ignore
                audit_trail=out["audit_trail"],  # type: ignore
                agent_results_used=out.get("used_agents", []),
            )

            # Persist in Chroma (best-effort)
            try:
                payload_to_store = resp.model_dump() if hasattr(resp, "model_dump") else resp.dict()
                upsert_agent_result(
                    application_id=resp.application_id,
                    agent_name="recommendation-explainability",
                    result=payload_to_store,
                )
            except Exception:
                pass

            return resp

    def _build_graph(self):
        g = StateGraph(Agent10State)
        g.add_node("collect_results", collect_results)
        g.add_node("consolidate_findings", consolidate_findings)
        g.add_node("compute_scores", compute_scores)
        g.add_node("derive_risks_and_status", derive_risks_and_status)
        g.add_node("generate_summary_and_recommendations", generate_summary_and_recommendations)
        g.add_node("build_validation_summary", build_validation_summary)
        g.add_node("build_register_and_audit", build_register_and_audit)
        g.add_node("finalize_output", finalize_output)

        g.set_entry_point("collect_results")
        g.add_edge("collect_results", "consolidate_findings")
        g.add_edge("consolidate_findings", "compute_scores")
        g.add_edge("compute_scores", "derive_risks_and_status")
        g.add_edge("derive_risks_and_status", "generate_summary_and_recommendations")
        g.add_edge("generate_summary_and_recommendations", "build_validation_summary")
        g.add_edge("build_validation_summary", "build_register_and_audit")
        g.add_edge("build_register_and_audit", "finalize_output")
        g.add_edge("finalize_output", END)
        return g.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = RecommendationExplainabilityAgent()
router = agent.get_router()