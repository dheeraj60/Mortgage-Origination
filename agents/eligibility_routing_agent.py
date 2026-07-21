from typing import Any, Dict, List, Literal, Optional, TypedDict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langgraph.graph import END, StateGraph

from agents.base_agent import AgentBase
from services.chroma_service import upsert_agent_result


ALLOWED_MORTGAGE_PURPOSES = {
    "Purchase",
    "Remortgage",
    "Buy to Let",
    "Home Purchase Plan",
    "HPP",
}

ALLOWED_PROPERTY_TYPES = {
    "Detached",
    "Semi Detached",
    "Flat",
    "Semi-Detached",
}

MIN_APPLICANT_AGE = 18
MAX_APPLICANT_AGE = 75
MAX_APPLICANTS = 4

CHECK_PRODUCT_PREFIX_MATCH = True


class Agent2Input(BaseModel):
    structured_package: Dict[str, Any] = Field(
        ...,
        description="Structured Application Package produced by Agent 1 for a single application",
    )


class Agent2Output(BaseModel):
    application_id: Optional[str]
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    score: float
    confidence_score: float
    issues: List[str]
    policy_exceptions: List[str]
    summary: str
    validated_fields: List[str]
    eligibility_report: Dict[str, Any]
    routing_validation_report: Dict[str, Any]
    agent_name: str = "eligibility-routing"


class Agent2State(TypedDict, total=False):
    package: Dict[str, Any]
    scope: Dict[str, Any]
    eligibility_ok: bool
    routing_ok: bool
    issues: List[str]
    policy_exceptions: List[str]
    pending_info: List[str]
    validated_fields: List[str]
    score: float
    confidence: float
    status: str
    summary: str
    eligibility_report: Dict[str, Any]
    routing_report: Dict[str, Any]


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in {"yes", "y", "true", "1", "uploaded", "pass"}


def extract_scope(state: Agent2State) -> Agent2State:
    package = state.get("package", {})

    applicant = package.get("applicant_profile") or {}
    if isinstance(applicant, list):
        applicant = applicant[0] if applicant else {}
    elif not isinstance(applicant, dict):
        applicant = {}

    property_profile = package.get("property_profile", {}) or {}
    financial_profile = package.get("financial_profile", {}) or {}
    product_profile = package.get("product_profile", {}) or {}
    external_reports = package.get("external_reports", {}) or {}
    cra_report = external_reports.get("cra_report", {}) or {}

    scope = {
        "application_id": package.get("application_id"),
        "age": applicant.get("age"),
        "residency": package.get("uk_resident") or applicant.get("residency"),
        "nationality": applicant.get("nationality"),
        "employment_status": applicant.get("employment"),
        "mortgage_purpose": package.get("mortgage_purpose"),
        "loan_amount": financial_profile.get("loan_amount"),
        "property_location_uk": property_profile.get("property_located_in_uk") or property_profile.get("uk_located"),
        "property_type": property_profile.get("property_type") or property_profile.get("type"),
        "property_purpose": property_profile.get("property_purpose"),
        "number_of_applicants": package.get("number_of_applicants"),
        "journey_type": package.get("journey_type"),
        "product_code": product_profile.get("product_code") or product_profile.get("code"),
        "routing_answers": package.get("routing_answers") or package.get("routing") or {},
        "system_decision": package.get("system_decision"),
        "dip_decision": cra_report.get("dip_decision"),
    }

    state["scope"] = scope
    state["issues"] = []
    state["policy_exceptions"] = []
    state["pending_info"] = []
    state["validated_fields"] = []
    return state


def validate_eligibility(state: Agent2State) -> Agent2State:
    scope = state["scope"]
    issues = state["issues"]
    policy_exceptions = state["policy_exceptions"]
    pending_info = state["pending_info"]
    validated_fields = state["validated_fields"]

    eligibility_ok = True

    age = scope.get("age")
    if age is None:
        pending_info.append("Age")
    else:
        validated_fields.append("Age")
        try:
            age_value = float(age)
            if age_value < MIN_APPLICANT_AGE:
                issues.append(f"Minimum age not met: {age_value}")
                policy_exceptions.append("Minimum age violation")
                eligibility_ok = False
            elif age_value > MAX_APPLICANT_AGE:
                issues.append(f"Age exceeds policy maximum: {age_value}")
                policy_exceptions.append("Maximum age violation")
                eligibility_ok = False
        except Exception:
            issues.append("Age value is invalid")
            policy_exceptions.append("Age format invalid")
            eligibility_ok = False

    residency = scope.get("residency")
    if residency is None:
        pending_info.append("Residency")
    else:
        validated_fields.append("Residency")
        if not _truthy(residency):
            issues.append("Residency rule failed")
            policy_exceptions.append("Residency rule failed")
            eligibility_ok = False

    mortgage_purpose = scope.get("mortgage_purpose")
    if mortgage_purpose is None:
        pending_info.append("Mortgage Purpose")
    else:
        validated_fields.append("Mortgage Purpose")
        if mortgage_purpose not in ALLOWED_MORTGAGE_PURPOSES:
            issues.append(f"Unsupported mortgage purpose: {mortgage_purpose}")
            policy_exceptions.append("Unsupported mortgage purpose")
            eligibility_ok = False

    property_location = scope.get("property_location_uk")
    if property_location is None:
        pending_info.append("Property Location")
    else:
        validated_fields.append("Property Location")
        if not _truthy(property_location):
            issues.append("Property located outside eligible region")
            policy_exceptions.append("Ineligible property region")
            eligibility_ok = False

    property_type = scope.get("property_type")
    if property_type is None:
        pending_info.append("Property Type")
    else:
        validated_fields.append("Property Type")
        if property_type not in ALLOWED_PROPERTY_TYPES:
            issues.append(f"Property type requires additional review: {property_type}")

    loan_amount = scope.get("loan_amount")
    if loan_amount is None:
        pending_info.append("Loan Amount")
    else:
        validated_fields.append("Loan Amount")
        try:
            if float(loan_amount) <= 0:
                issues.append("Loan amount must be greater than zero")
                policy_exceptions.append("Invalid loan amount")
                eligibility_ok = False
        except Exception:
            issues.append("Loan amount is invalid")
            policy_exceptions.append("Invalid loan amount")
            eligibility_ok = False

    number_of_applicants = scope.get("number_of_applicants")
    if number_of_applicants is None:
        pending_info.append("Number of Applicants")
    else:
        validated_fields.append("Number of Applicants")
        try:
            applicant_count = int(number_of_applicants)
            if applicant_count <= 0:
                issues.append("Number of applicants must be at least 1")
                policy_exceptions.append("Invalid applicant count")
                eligibility_ok = False
            elif applicant_count > MAX_APPLICANTS:
                issues.append(f"Number of applicants exceeds policy maximum: {applicant_count}")
                policy_exceptions.append("Applicant count exceeds limit")
                eligibility_ok = False
        except Exception:
            issues.append("Number of applicants is invalid")
            policy_exceptions.append("Invalid applicant count")
            eligibility_ok = False

    state["eligibility_ok"] = eligibility_ok
    return state


def validate_routing(state: Agent2State) -> Agent2State:
    scope = state["scope"]
    issues = state["issues"]
    pending_info = state["pending_info"]
    validated_fields = state["validated_fields"]

    routing_ok = True

    journey_type = scope.get("journey_type")
    product_code = scope.get("product_code")

    if journey_type is None:
        pending_info.append("Journey Type")
    else:
        validated_fields.append("Journey Type")

    if product_code is None:
        pending_info.append("Product Code")
    else:
        validated_fields.append("Product Code")

    if CHECK_PRODUCT_PREFIX_MATCH and journey_type and product_code:
        if not str(product_code).upper().startswith(str(journey_type).upper()):
            issues.append(
                f"Incorrect route: product family does not match journey type ({product_code} vs {journey_type})"
            )
            routing_ok = False

    property_purpose = scope.get("property_purpose")
    if property_purpose:
        validated_fields.append("Property Purpose")
        if (
            str(scope.get("mortgage_purpose", "")).lower() == "buy to let"
            and str(property_purpose).lower() != "buy to let"
        ):
            issues.append("Buy-to-Let mortgage purpose does not align with property purpose")
            routing_ok = False

    dip_decision = scope.get("dip_decision")
    system_decision = scope.get("system_decision")
    if dip_decision:
        validated_fields.append("DIP Decision")
    if system_decision:
        validated_fields.append("System Decision")

    if dip_decision and system_decision:
        if str(dip_decision).strip().lower() == "refer" and str(system_decision).strip().lower() == "approved":
            issues.append("Routing discrepancy: DIP decision is Refer but system decision is Approved")
            routing_ok = False

    state["routing_ok"] = routing_ok
    return state


def score_and_decide(state: Agent2State) -> Agent2State:
    issues = state.get("issues", [])
    policy_exceptions = state.get("policy_exceptions", [])
    pending_info = state.get("pending_info", [])
    eligibility_ok = state.get("eligibility_ok", False)
    routing_ok = state.get("routing_ok", False)

    score = 1.0
    score -= min(len(issues) * 0.1, 0.4)
    score -= min(len(policy_exceptions) * 0.15, 0.4)

    if not routing_ok:
        score -= 0.1

    score = max(0.0, min(1.0, score))

    confidence = score - (0.05 * len(pending_info))
    confidence = max(0.0, min(1.0, confidence))

    critical_pending = {"Age", "Residency", "Mortgage Purpose", "Property Location", "Loan Amount"}
    has_critical_pending = any(item in critical_pending for item in pending_info)

    if has_critical_pending:
        status = "PENDING_INFORMATION"
        summary = "Unable to determine eligibility because mandatory routing or eligibility data is missing."
    elif not eligibility_ok:
        status = "FAIL"
        summary = "Applicant is not eligible based on routing or eligibility policy rules."
    elif not routing_ok or any("additional review" in issue.lower() for issue in issues):
        status = "WARNING"
        summary = "Minor routing or property eligibility issues detected; additional review is recommended."
    else:
        status = "PASS"
        summary = "Applicant satisfies eligibility and routing validation requirements."

    state["score"] = round(score, 4)
    state["confidence"] = round(confidence, 4)
    state["status"] = status
    state["summary"] = summary
    return state


def build_report(state: Agent2State) -> Agent2State:
    eligibility_report = {
        "eligible": bool(state.get("eligibility_ok", False)),
        "not_eligible": not bool(state.get("eligibility_ok", False)),
        "additional_review_required": any(
            "additional review" in issue.lower() for issue in state.get("issues", [])
        ),
    }

    routing_report = {
        "correct_route": bool(state.get("routing_ok", False)),
        "incorrect_route": not bool(state.get("routing_ok", False)),
        "routing_issues": state.get("issues", []),
    }

    state["eligibility_report"] = eligibility_report
    state["routing_report"] = routing_report
    return state


class EligibilityRoutingAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("eligibility-routing")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=Agent2Output, summary="Run Eligibility & Routing Validation Agent")
        async def run(payload: Agent2Input) -> Agent2Output:
            package = payload.structured_package

            if not isinstance(package, dict):
                raise HTTPException(status_code=400, detail="structured_package must be an object")

            result = self.graph.invoke({"package": package})

            response = Agent2Output(
                application_id=package.get("application_id"),
                status=result["status"],
                score=result["score"],
                confidence_score=round(result["confidence"] * 100.0, 2),
                issues=result.get("issues", []),
                policy_exceptions=result.get("policy_exceptions", []),
                summary=result.get("summary", ""),
                validated_fields=result.get("validated_fields", []),
                eligibility_report=result.get("eligibility_report", {}),
                routing_validation_report=result.get("routing_report", {}),
            )

            try:
                payload_to_store = response.model_dump() if hasattr(response, "model_dump") else response.dict()
                upsert_agent_result(
                    application_id=response.application_id or "unknown",
                    agent_name="eligibility-routing",
                    result=payload_to_store,
                )
            except Exception:
                pass

            return response

    def _build_graph(self):
        graph = StateGraph(Agent2State)

        graph.add_node("extract_scope", extract_scope)
        graph.add_node("validate_eligibility", validate_eligibility)
        graph.add_node("validate_routing", validate_routing)
        graph.add_node("score_and_decide", score_and_decide)
        graph.add_node("build_report", build_report)

        graph.set_entry_point("extract_scope")
        graph.add_edge("extract_scope", "validate_eligibility")
        graph.add_edge("validate_eligibility", "validate_routing")
        graph.add_edge("validate_routing", "score_and_decide")
        graph.add_edge("score_and_decide", "build_report")
        graph.add_edge("build_report", END)

        return graph.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = EligibilityRoutingAgent()
router = agent.get_router()