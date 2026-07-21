from typing import Any, Dict, List, Literal, Optional, TypedDict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langgraph.graph import END, StateGraph

from agents.base_agent import AgentBase
from services.chroma_service import (
    list_agent_results_for_application,
    upsert_agent_result,
)


REQUIRED_AGENTS = [
    "eligibility-routing",
    "product-esis",
    "affordability-financial",
    "credit-risk",
    "property-valuation",
    "document-intelligence",
]

CRITICAL_KEYWORDS = {
    "fraud",
    "sanctions",
    "bankruptcy",
    "decline",
    "authenticity failure",
    "policy breach",
    "not acceptable",
    "fail",
    "critical",
}

HIGH_KEYWORDS = {
    "missing",
    "pending",
    "lti exceeds",
    "dti exceeds",
    "stress test failed",
    "avm differs",
    "expired",
    "altered",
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


class Agent8Input(BaseModel):
    application_id: str = Field(
        ...,
        description="Application ID used to fetch Agent 2 to Agent 7 results from ChromaDB",
    )


class Agent8Output(BaseModel):
    application_id: str
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    score: float
    confidence_score: float
    summary: str
    compliance_summary: Dict[str, Any]
    policy_exception_register: List[Dict[str, Any]]
    outstanding_actions: List[str]
    readiness_status: Literal[
        "Ready for Decision Validation",
        "Manual Review Required",
        "Cannot Proceed",
    ]
    agent_results_summary: Dict[str, Any]
    agent_name: str = "compliance-policy"


class Agent8State(TypedDict, total=False):
    application_id: str
    agent_results: Dict[str, Dict[str, Any]]
    missing_agents: List[str]
    pending_agents: List[str]
    fail_agents: List[str]
    warning_agents: List[str]
    pass_agents: List[str]
    consolidated_issues: List[Dict[str, Any]]
    grouped_exceptions: Dict[str, List[Dict[str, Any]]]
    compliance_level: str
    conflicting_findings: bool
    mandatory_validations_completed: bool
    mandatory_evidence_available: bool
    unresolved_policy_breaches_present: bool
    policy_exceptions_awaiting_approval: bool
    score: float
    confidence: float
    status: str
    summary: str
    readiness_status: str
    outstanding_actions: List[str]
    compliance_summary: Dict[str, Any]
    policy_exception_register: List[Dict[str, Any]]
    agent_results_summary: Dict[str, Any]


def _lower_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _dedupe_strings(values: List[str]) -> List[str]:
    seen = set()
    output = []
    for item in values:
        key = item.strip().lower()
        if key not in seen:
            seen.add(key)
            output.append(item)
    return output


def classify_severity(message: str, source_status: str, is_policy_exception: bool) -> str:
    text = _lower_text(message)

    if source_status == "FAIL":
        return "Critical"

    if is_policy_exception:
        if any(keyword in text for keyword in CRITICAL_KEYWORDS):
            return "Critical"
        return "High"

    if any(keyword in text for keyword in CRITICAL_KEYWORDS):
        return "Critical"
    if any(keyword in text for keyword in HIGH_KEYWORDS):
        return "High"
    if any(keyword in text for keyword in MEDIUM_KEYWORDS):
        return "Medium"

    return "Low"


def classify_category(agent_name: str, message: str) -> str:
    if agent_name == "eligibility-routing":
        return "Eligibility and Routing"
    if agent_name == "product-esis":
        return "Product and ESIS"
    if agent_name == "affordability-financial":
        return "Affordability and Financial"
    if agent_name == "credit-risk":
        return "Credit Risk"
    if agent_name == "property-valuation":
        return "Property and Valuation"
    if agent_name == "document-intelligence":
        return "Documents and Evidence"
    return "General Compliance"


def collect_findings(state: Agent8State) -> Agent8State:
    application_id = state["application_id"]
    results = list_agent_results_for_application(application_id)

    state["agent_results"] = results

    missing_agents = [agent for agent in REQUIRED_AGENTS if agent not in results]
    state["missing_agents"] = missing_agents

    fail_agents: List[str] = []
    warning_agents: List[str] = []
    pending_agents: List[str] = []
    pass_agents: List[str] = []

    consolidated: List[Dict[str, Any]] = []
    dedupe_keys = set()

    for agent_name in REQUIRED_AGENTS:
        result = results.get(agent_name)
        if not result:
            continue

        status = str(result.get("status", "")).strip().upper()

        if status == "FAIL":
            fail_agents.append(agent_name)
        elif status == "WARNING":
            warning_agents.append(agent_name)
        elif status == "PENDING_INFORMATION":
            pending_agents.append(agent_name)
        elif status == "PASS":
            pass_agents.append(agent_name)

        issues = result.get("issues", []) or []
        policy_exceptions = result.get("policy_exceptions", []) or []

        for issue in issues:
            key = (agent_name, "issue", str(issue).strip().lower())
            if key in dedupe_keys:
                continue
            dedupe_keys.add(key)
            consolidated.append(
                {
                    "source_agent": agent_name,
                    "type": "issue",
                    "message": issue,
                    "severity": classify_severity(issue, status, False),
                    "category": classify_category(agent_name, issue),
                }
            )

        for exception in policy_exceptions:
            key = (agent_name, "policy_exception", str(exception).strip().lower())
            if key in dedupe_keys:
                continue
            dedupe_keys.add(key)
            consolidated.append(
                {
                    "source_agent": agent_name,
                    "type": "policy_exception",
                    "message": exception,
                    "severity": classify_severity(exception, status, True),
                    "category": classify_category(agent_name, exception),
                }
            )

    state["fail_agents"] = fail_agents
    state["warning_agents"] = warning_agents
    state["pending_agents"] = pending_agents
    state["pass_agents"] = pass_agents
    state["consolidated_issues"] = consolidated
    return state


def consolidate_policy_exceptions(state: Agent8State) -> Agent8State:
    grouped: Dict[str, List[Dict[str, Any]]] = {}

    for item in state.get("consolidated_issues", []):
        category = item["category"]
        grouped.setdefault(category, []).append(item)

    state["grouped_exceptions"] = grouped
    state["policy_exception_register"] = state.get("consolidated_issues", [])
    return state


def evaluate_compliance(state: Agent8State) -> Agent8State:
    missing_agents = state.get("missing_agents", [])
    fail_agents = state.get("fail_agents", [])
    warning_agents = state.get("warning_agents", [])
    pending_agents = state.get("pending_agents", [])
    pass_agents = state.get("pass_agents", [])
    consolidated = state.get("consolidated_issues", [])
    results = state.get("agent_results", {})

    mandatory_validations_completed = len(missing_agents) == 0
    unresolved_policy_breaches_present = len(fail_agents) > 0 or any(
        item.get("type") == "policy_exception" and item.get("severity") == "Critical"
        for item in consolidated
    )

    policy_exceptions_awaiting_approval = (
        len(warning_agents) > 0
        or any(item.get("severity") in {"High", "Medium"} for item in consolidated)
    )

    document_result = results.get("document-intelligence", {})
    evidence_report = document_result.get("document_verification_report", {}) or {}
    evidence_status = _lower_text(evidence_report.get("evidence_assessment"))
    mandatory_evidence_available = evidence_status == "sufficient"

    conflicting_findings = False
    if pass_agents and fail_agents:
        conflicting_findings = True
    if "credit-risk" in results and "eligibility-routing" in results:
        credit_status = _lower_text(results["credit-risk"].get("status"))
        eligibility_status = _lower_text(results["eligibility-routing"].get("status"))
        if credit_status == "fail" and eligibility_status == "pass":
            conflicting_findings = True

    if not mandatory_validations_completed or len(pending_agents) > 0:
        compliance_level = "Pending Information"
    elif unresolved_policy_breaches_present:
        compliance_level = "Non-compliant"
    elif policy_exceptions_awaiting_approval or conflicting_findings:
        compliance_level = "Compliant with warnings"
    else:
        compliance_level = "Fully compliant"

    state["mandatory_validations_completed"] = mandatory_validations_completed
    state["unresolved_policy_breaches_present"] = unresolved_policy_breaches_present
    state["policy_exceptions_awaiting_approval"] = policy_exceptions_awaiting_approval
    state["mandatory_evidence_available"] = mandatory_evidence_available
    state["conflicting_findings"] = conflicting_findings
    state["compliance_level"] = compliance_level
    return state


def prioritize_issues(state: Agent8State) -> Agent8State:
    consolidated = state.get("consolidated_issues", [])

    def severity_rank(item: Dict[str, Any]) -> int:
        severity = item.get("severity", "Low")
        order = {
            "Critical": 0,
            "High": 1,
            "Medium": 2,
            "Low": 3,
        }
        return order.get(severity, 4)

    consolidated_sorted = sorted(consolidated, key=severity_rank)
    state["policy_exception_register"] = consolidated_sorted
    return state


def generate_compliance_summary(state: Agent8State) -> Agent8State:
    missing_agents = state.get("missing_agents", [])
    pending_agents = state.get("pending_agents", [])
    fail_agents = state.get("fail_agents", [])
    warning_agents = state.get("warning_agents", [])
    pass_agents = state.get("pass_agents", [])

    actions: List[str] = []

    for agent in missing_agents:
        actions.append(f"Run missing validation agent: {agent}")

    for agent in pending_agents:
        actions.append(f"Await mandatory information from: {agent}")

    for agent in fail_agents:
        actions.append(f"Resolve critical policy breach from: {agent}")

    for agent in warning_agents:
        actions.append(f"Manual review or approval required for: {agent}")

    actions = _dedupe_strings(actions)

    score = 1.0
    score -= min(len(fail_agents) * 0.2, 0.6)
    score -= min(len(warning_agents) * 0.08, 0.3)
    score -= min(len(pending_agents) * 0.1, 0.4)
    score -= min(len(missing_agents) * 0.1, 0.4)

    if state.get("conflicting_findings", False):
        score -= 0.1

    score = max(0.0, min(1.0, score))
    confidence = max(0.0, min(1.0, score - (0.03 * len(actions))))

    if missing_agents or pending_agents:
        status = "PENDING_INFORMATION"
        readiness_status = "Cannot Proceed"
        summary = "Mandatory validations or evidence are still pending."
    elif fail_agents or state.get("unresolved_policy_breaches_present", False):
        status = "FAIL"
        readiness_status = "Cannot Proceed"
        summary = "Critical policy breaches remain unresolved."
    elif warning_agents or state.get("policy_exceptions_awaiting_approval", False) or state.get("conflicting_findings", False):
        status = "WARNING"
        readiness_status = "Manual Review Required"
        summary = "Application is broadly compliant but requires manual review or exception approval."
    else:
        status = "PASS"
        readiness_status = "Ready for Decision Validation"
        summary = "All mandatory validations completed and no unresolved policy exceptions remain."

    compliance_summary = {
        "mandatory_validations_completed": state.get("mandatory_validations_completed", False),
        "mandatory_evidence_available": state.get("mandatory_evidence_available", False),
        "conflicting_agent_findings": state.get("conflicting_findings", False),
        "unresolved_policy_breaches_present": state.get("unresolved_policy_breaches_present", False),
        "policy_exceptions_awaiting_approval": state.get("policy_exceptions_awaiting_approval", False),
        "compliance_level": state.get("compliance_level"),
    }

    agent_results_summary = {
        "pass_agents": pass_agents,
        "warning_agents": warning_agents,
        "fail_agents": fail_agents,
        "pending_agents": pending_agents,
        "missing_agents": missing_agents,
    }

    state["outstanding_actions"] = actions
    state["score"] = round(score, 4)
    state["confidence"] = round(confidence, 4)
    state["status"] = status
    state["summary"] = summary
    state["readiness_status"] = readiness_status
    state["compliance_summary"] = compliance_summary
    state["agent_results_summary"] = agent_results_summary
    return state


class CompliancePolicyAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("compliance-policy")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=Agent8Output, summary="Run Compliance & Policy Exception Management Agent")
        async def run(payload: Agent8Input) -> Agent8Output:
            application_id = payload.application_id
            if not application_id:
                raise HTTPException(status_code=400, detail="application_id is required")

            result = self.graph.invoke({"application_id": application_id})

            response = Agent8Output(
                application_id=application_id,
                status=result["status"],
                score=result["score"],
                confidence_score=round(result["confidence"] * 100.0, 2),
                summary=result["summary"],
                compliance_summary=result.get("compliance_summary", {}),
                policy_exception_register=result.get("policy_exception_register", []),
                outstanding_actions=result.get("outstanding_actions", []),
                readiness_status=result["readiness_status"],
                agent_results_summary=result.get("agent_results_summary", {}),
            )

            try:
                payload_to_store = response.model_dump() if hasattr(response, "model_dump") else response.dict()
                upsert_agent_result(
                    application_id=response.application_id,
                    agent_name="compliance-policy",
                    result=payload_to_store,
                )
            except Exception:
                pass

            return response

    def _build_graph(self):
        graph = StateGraph(Agent8State)

        graph.add_node("collect_findings", collect_findings)
        graph.add_node("consolidate_policy_exceptions", consolidate_policy_exceptions)
        graph.add_node("evaluate_compliance", evaluate_compliance)
        graph.add_node("prioritize_issues", prioritize_issues)
        graph.add_node("generate_compliance_summary", generate_compliance_summary)

        graph.set_entry_point("collect_findings")
        graph.add_edge("collect_findings", "consolidate_policy_exceptions")
        graph.add_edge("consolidate_policy_exceptions", "evaluate_compliance")
        graph.add_edge("evaluate_compliance", "prioritize_issues")
        graph.add_edge("prioritize_issues", "generate_compliance_summary")
        graph.add_edge("generate_compliance_summary", END)

        return graph.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = CompliancePolicyAgent()
router = agent.get_router()