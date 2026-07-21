from typing import Any, Dict, List, Literal, Optional, TypedDict
from datetime import datetime
from math import isfinite

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langgraph.graph import END, StateGraph

from agents.base_agent import AgentBase
from services.chroma_service import upsert_agent_result


PRODUCT_CATALOG = {
    "HPP0001": {
        "active": True,
        "expiry": "31-Dec-2026",
        "family": "HPP",
        "allowed_purposes": {"Purchase"},
        "min_loan": 50000,
        "max_loan": 2000000,
        "max_ltv_ratio": 0.90,
        "min_deposit_ratio": 0.10,
        "interest_min": 4.0,
        "interest_max": 5.0,
        "allowed_property_types": {"Detached", "Semi Detached", "Flat"},
        "allowed_employment": {"Permanent", "Permanet", "Contractor", "Self Employed"},
    },
    "HPP001": {
        "active": True,
        "expiry": "31-Dec-2026",
        "family": "HPP",
        "allowed_purposes": {"Remortgage", "Purchase"},
        "min_loan": 50000,
        "max_loan": 2000000,
        "max_ltv_ratio": 0.85,
        "min_deposit_ratio": 0.15,
        "interest_min": 4.5,
        "interest_max": 5.5,
        "allowed_property_types": {"Detached", "Semi Detached", "Flat"},
        "allowed_employment": {"Permanent", "Permanet", "Contractor", "Self Employed"},
    },
    "HPP002": {
        "active": True,
        "expiry": "31-Dec-2026",
        "family": "HPP",
        "allowed_purposes": {"Purchase", "Remortgage"},
        "min_loan": 50000,
        "max_loan": 2000000,
        "max_ltv_ratio": 0.85,
        "min_deposit_ratio": 0.15,
        "interest_min": 4.2,
        "interest_max": 4.6,
        "allowed_property_types": {"Detached", "Semi Detached", "Flat"},
        "allowed_employment": {"Permanent", "Permanet", "Contractor", "Self Employed"},
    },
    "HPP003": {
        "active": True,
        "expiry": "31-Dec-2026",
        "family": "HPP",
        "allowed_purposes": {"Purchase", "Remortgage"},
        "min_loan": 50000,
        "max_loan": 2000000,
        "max_ltv_ratio": 0.85,
        "min_deposit_ratio": 0.15,
        "interest_min": 4.7,
        "interest_max": 5.2,
        "allowed_property_types": {"Detached", "Semi Detached", "Flat"},
        "allowed_employment": {"Permanent", "Permanet", "Contractor", "Self Employed"},
    },
}


INTEREST_TOLERANCE = 0.05
MONTHLY_TOLERANCE = 25.0
APRC_TOLERANCE = 0.2
REVERSION_TOLERANCE = 25.0
NEAR_EXPIRY_MONTHS = 6


class Agent3Input(BaseModel):
    structured_package: Dict[str, Any] = Field(
        ...,
        description="Structured Application Package from Agent 1/2 (single application)",
    )


class Agent3Output(BaseModel):
    application_id: Optional[str]
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    score: float
    confidence_score: float
    issues: List[str]
    policy_exceptions: List[str]
    summary: str
    validated_fields: List[str]
    product_validation_report: Dict[str, Any]
    esis_validation_report: Dict[str, Any]
    agent_name: str = "product-esis"


class Agent3State(TypedDict, total=False):
    package: Dict[str, Any]
    scope: Dict[str, Any]
    issues: List[str]
    policy_exceptions: List[str]
    pending_info: List[str]
    validated_fields: List[str]
    product_ok: bool
    product_recommendation: Optional[Dict[str, Any]]
    near_expiry: bool
    loan_params_ok: bool
    ltv_recalc: Optional[float]
    esis_ok: bool
    esis_calc: Dict[str, Any]
    esis_diff: Dict[str, Any]
    score: float
    confidence: float
    status: str
    summary: str
    product_report: Dict[str, Any]
    esis_report: Dict[str, Any]


def _parse_date(dt_str: Optional[str]) -> Optional[datetime]:
    if not dt_str:
        return None

    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d-%b-%Y", "%d-%B-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(str(dt_str), fmt)
        except Exception:
            continue

    for fmt in ("%d-%b-%Y", "%d-%b-%y"):
        try:
            return datetime.strptime(str(dt_str), fmt)
        except Exception:
            continue

    return None


def _months_until(target: Optional[datetime]) -> Optional[int]:
    if not target:
        return None

    today = datetime.today()
    year_diff = target.year - today.year
    month_diff = target.month - today.month
    return (year_diff * 12) + month_diff


def _amortized_monthly_payment(
    principal: float,
    rate_percent: float,
    term_years: float,
) -> Optional[float]:
    if principal is None or rate_percent is None or term_years is None:
        return None

    try:
        months = int(float(term_years) * 12)
        monthly_rate = float(rate_percent) / 100.0 / 12.0

        if months <= 0:
            return None

        if monthly_rate == 0:
            return principal / months

        numerator = principal * monthly_rate * (1 + monthly_rate) ** months
        denominator = (1 + monthly_rate) ** months - 1

        if denominator == 0:
            return None

        return float(numerator / denominator)
    except Exception:
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        converted = float(value)
        return converted if isfinite(converted) else None
    except Exception:
        return None


def extract_scope(state: Agent3State) -> Agent3State:
    package = state.get("package", {})

    applicant = package.get("applicant_profile")
    if isinstance(applicant, list):
        applicant = applicant[0] if applicant else {}
    elif not isinstance(applicant, dict):
        applicant = {}

    property_profile = package.get("property_profile", {}) or {}
    financial_profile = package.get("financial_profile", {}) or {}
    product_profile = package.get("product_profile", {}) or {}

    scope = {
        "application_id": package.get("application_id"),
        "risk_category": applicant.get("risk_category"),
        "employment": applicant.get("employment"),
        "mortgage_purpose": package.get("mortgage_purpose"),
        "loan_amount": _safe_float(financial_profile.get("loan_amount")),
        "loan_term": _safe_float(financial_profile.get("loan_term_years") or financial_profile.get("loan_term")),
        "deposit": _safe_float(financial_profile.get("deposit")),
        "property_value": _safe_float(property_profile.get("value") or property_profile.get("property_value")),
        "purchase_price": _safe_float(property_profile.get("purchase_price")),
        "property_type": property_profile.get("type") or property_profile.get("property_type"),
        "product_code": product_profile.get("code") or product_profile.get("product_code"),
        "interest_rate": _safe_float(product_profile.get("interest_rate")),
        "product_fee": _safe_float(product_profile.get("fee") or product_profile.get("product_fee")),
        "erc": product_profile.get("erc"),
        "product_expiry": product_profile.get("expiry") or product_profile.get("product_expiry"),
        "sys_monthly_payment": _safe_float(financial_profile.get("monthly_payment")),
        "sys_aprc": _safe_float(product_profile.get("aprc")),
        "sys_total_repayment": _safe_float(product_profile.get("total_repayment")),
        "sys_initial_payment": _safe_float(product_profile.get("initial_monthly_payment")),
        "sys_reversion_rate": _safe_float(product_profile.get("reversion_rate")),
        "sys_reversion_payment": _safe_float(product_profile.get("reversion_payment")),
        "esis_generated": product_profile.get("esis_generated"),
        "journey_type": package.get("journey_type"),
    }

    state["scope"] = scope
    state["issues"] = []
    state["policy_exceptions"] = []
    state["pending_info"] = []
    state["validated_fields"] = []
    return state


def validate_product_selection(state: Agent3State) -> Agent3State:
    scope = state["scope"]
    issues = state["issues"]
    policy_exceptions = state["policy_exceptions"]
    validated_fields = state["validated_fields"]
    pending_info = state["pending_info"]

    product_ok = True
    near_expiry = False

    product_code = scope.get("product_code")
    if not product_code:
        pending_info.append("Product Code")
        product_ok = False
    else:
        validated_fields.append("Product Code")
        product = PRODUCT_CATALOG.get(str(product_code))

        if not product:
            issues.append(f"Product not found in catalogue: {product_code}")
            policy_exceptions.append("Unknown product code")
            product_ok = False
        else:
            if not product.get("active", False):
                issues.append("Product is not active")
                policy_exceptions.append("Inactive product")
                product_ok = False

            expiry_dt = _parse_date(product.get("expiry"))
            months_left = _months_until(expiry_dt)
            if months_left is not None:
                if months_left < 0:
                    issues.append("Product expired")
                    policy_exceptions.append("Product expired")
                    product_ok = False
                elif months_left <= NEAR_EXPIRY_MONTHS:
                    issues.append("Product nearing expiry")
                    near_expiry = True

            mortgage_purpose = scope.get("mortgage_purpose")
            if mortgage_purpose is None:
                pending_info.append("Mortgage Purpose")
            else:
                validated_fields.append("Mortgage Purpose")
                if mortgage_purpose not in product.get("allowed_purposes", set()):
                    issues.append(f"Mortgage purpose not supported by product: {mortgage_purpose}")
                    policy_exceptions.append("Product-purpose mismatch")
                    product_ok = False

            employment = scope.get("employment")
            if employment:
                validated_fields.append("Employment")
                if employment not in product.get("allowed_employment", set()):
                    issues.append(f"Employment type not supported by product: {employment}")
                    policy_exceptions.append("Employment rule violation")

            property_type = scope.get("property_type")
            if property_type:
                validated_fields.append("Property Type")
                if property_type not in product.get("allowed_property_types", set()):
                    issues.append(f"Property type not allowed by product: {property_type}")
            else:
                pending_info.append("Property Type")

            interest_rate = scope.get("interest_rate")
            if interest_rate is None:
                pending_info.append("Interest Rate")
            else:
                validated_fields.append("Interest Rate")
                interest_min = product.get("interest_min")
                interest_max = product.get("interest_max")

                if interest_min is not None and interest_rate < (interest_min - INTEREST_TOLERANCE):
                    issues.append(f"Interest rate below product floor: {interest_rate} < {interest_min}")
                    policy_exceptions.append("Interest rate invalid")
                    product_ok = False

                if interest_max is not None and interest_rate > (interest_max + INTEREST_TOLERANCE):
                    issues.append(f"Interest rate above product cap: {interest_rate} > {interest_max}")
                    policy_exceptions.append("Interest rate invalid")
                    product_ok = False

    state["product_ok"] = product_ok
    state["near_expiry"] = near_expiry
    return state


def validate_loan_parameters(state: Agent3State) -> Agent3State:
    scope = state["scope"]
    issues = state["issues"]
    policy_exceptions = state["policy_exceptions"]
    validated_fields = state["validated_fields"]
    pending_info = state["pending_info"]

    loan_params_ok = True

    product_code = scope.get("product_code")
    product = PRODUCT_CATALOG.get(str(product_code)) if product_code else None

    loan_amount = scope.get("loan_amount")
    loan_term = scope.get("loan_term")
    property_value = scope.get("property_value")
    purchase_price = scope.get("purchase_price")
    deposit = scope.get("deposit")

    if loan_amount is None:
        pending_info.append("Loan Amount")
        loan_params_ok = False
    else:
        validated_fields.append("Loan Amount")

    if loan_term is None:
        pending_info.append("Loan Term")
    else:
        validated_fields.append("Loan Term")
        if loan_term <= 0:
            issues.append("Loan term must be positive")
            policy_exceptions.append("Loan term invalid")
            loan_params_ok = False

    denominator = property_value if property_value else purchase_price
    ltv_recalc = None
    if loan_amount is not None and denominator and denominator > 0:
        ltv_recalc = loan_amount / denominator
        state["ltv_recalc"] = round(ltv_recalc, 6)
        validated_fields.append("LTV (recalculated)")
    else:
        pending_info.append("Property Value or Purchase Price")

    if product:
        min_loan = product.get("min_loan")
        max_loan = product.get("max_loan")

        if loan_amount is not None:
            if min_loan is not None and loan_amount < min_loan:
                issues.append(f"Loan amount below product minimum: {loan_amount} < {min_loan}")
                policy_exceptions.append("Loan amount below minimum")
                loan_params_ok = False

            if max_loan is not None and loan_amount > max_loan:
                issues.append(f"Loan amount above product maximum: {loan_amount} > {max_loan}")
                policy_exceptions.append("Loan amount above maximum")
                loan_params_ok = False

        max_ltv = product.get("max_ltv_ratio")
        if max_ltv is not None and ltv_recalc is not None and ltv_recalc > (max_ltv + 0.01):
            issues.append(
                f"LTV exceeds product maximum: {round(ltv_recalc * 100, 2)}% > {int(max_ltv * 100)}%"
            )
            policy_exceptions.append("LTV above product maximum")
            loan_params_ok = False

        if deposit is not None and denominator and denominator > 0:
            deposit_ratio = deposit / denominator
            min_deposit_ratio = product.get("min_deposit_ratio")

            if min_deposit_ratio is not None and deposit_ratio < (min_deposit_ratio - 0.01):
                issues.append(
                    f"Deposit below product minimum: {round(deposit_ratio * 100, 2)}% < {int(min_deposit_ratio * 100)}%"
                )
                policy_exceptions.append("Deposit below minimum")
                loan_params_ok = False

            validated_fields.append("Deposit")

    state["loan_params_ok"] = loan_params_ok
    return state


def recalc_esis(state: Agent3State) -> Agent3State:
    scope = state["scope"]
    validated_fields = state["validated_fields"]

    principal = scope.get("loan_amount")
    interest_rate = scope.get("interest_rate")
    loan_term = scope.get("loan_term")
    product_fee = scope.get("product_fee") or 0.0
    reversion_rate = scope.get("sys_reversion_rate")

    monthly_calc = (
        _amortized_monthly_payment(principal, interest_rate, loan_term)
        if None not in (principal, interest_rate, loan_term)
        else None
    )

    aprc_calc = None
    if principal and interest_rate is not None and loan_term:
        try:
            aprc_calc = float(interest_rate) + ((float(product_fee) / float(principal)) * (100.0 / float(loan_term)))
        except Exception:
            aprc_calc = None

    total_calc = None
    if monthly_calc is not None and loan_term is not None:
        total_calc = monthly_calc * int(loan_term * 12) + product_fee

    initial_payment_calc = monthly_calc

    reversion_payment_calc = None
    if principal and reversion_rate is not None and loan_term:
        reversion_payment_calc = _amortized_monthly_payment(principal, reversion_rate, loan_term)

    state["esis_calc"] = {
        "monthly_payment": round(monthly_calc, 2) if monthly_calc is not None else None,
        "aprc": round(aprc_calc, 3) if aprc_calc is not None else None,
        "total_repayment": round(total_calc, 2) if total_calc is not None else None,
        "initial_payment": round(initial_payment_calc, 2) if initial_payment_calc is not None else None,
        "reversion_payment": round(reversion_payment_calc, 2) if reversion_payment_calc is not None else None,
    }

    validated_fields.extend(
        ["ESIS Monthly", "ESIS APRC", "ESIS Total", "ESIS Initial", "ESIS Reversion"]
    )
    return state


def compare_results(state: Agent3State) -> Agent3State:
    scope = state["scope"]
    calculated = state.get("esis_calc", {})
    issues = state["issues"]

    esis_ok = True
    differences: Dict[str, Any] = {}

    def _diff_check(system_value: Optional[float], calculated_value: Optional[float], tolerance: float, label: str):
        nonlocal esis_ok

        if system_value is None or calculated_value is None:
            return

        delta = abs(system_value - calculated_value)
        differences[label] = {
            "system": system_value,
            "calculated": calculated_value,
            "delta": round(delta, 4),
        }

        if delta > tolerance:
            issues.append(f"{label} differs by {delta} beyond tolerance")
            esis_ok = False

    _diff_check(
        scope.get("sys_monthly_payment"),
        calculated.get("monthly_payment"),
        MONTHLY_TOLERANCE,
        "Monthly payment",
    )
    _diff_check(
        scope.get("sys_aprc"),
        calculated.get("aprc"),
        APRC_TOLERANCE,
        "APRC",
    )
    _diff_check(
        scope.get("sys_total_repayment"),
        calculated.get("total_repayment"),
        MONTHLY_TOLERANCE * 10,
        "Total repayment",
    )
    _diff_check(
        scope.get("sys_initial_payment"),
        calculated.get("initial_payment"),
        MONTHLY_TOLERANCE,
        "Initial payment",
    )

    sys_reversion_payment = scope.get("sys_reversion_payment")
    if sys_reversion_payment is not None and calculated.get("reversion_payment") is not None:
        _diff_check(
            sys_reversion_payment,
            calculated.get("reversion_payment"),
            REVERSION_TOLERANCE,
            "Reversion payment",
        )

    state["esis_ok"] = esis_ok
    state["esis_diff"] = differences
    return state


def product_recommendation(state: Agent3State) -> Agent3State:
    scope = state["scope"]
    issues = state["issues"]

    product_code = scope.get("product_code")
    interest_rate = scope.get("interest_rate")
    mortgage_purpose = scope.get("mortgage_purpose")
    property_type = scope.get("property_type")

    best_match: Optional[Dict[str, Any]] = None

    if product_code and interest_rate is not None and mortgage_purpose:
        selected_family = PRODUCT_CATALOG.get(product_code, {}).get("family")

        for other_code, details in PRODUCT_CATALOG.items():
            if other_code == product_code:
                continue
            if not details.get("active", False):
                continue
            if selected_family and details.get("family") != selected_family:
                continue
            if mortgage_purpose not in details.get("allowed_purposes", set()):
                continue
            if property_type and property_type not in details.get("allowed_property_types", set()):
                continue

            candidate_interest_min = details.get("interest_min")
            if candidate_interest_min is None:
                continue

            if candidate_interest_min + INTEREST_TOLERANCE < interest_rate:
                recommendation = {
                    "product_code": other_code,
                    "reason": f"Lower interest range available ({candidate_interest_min}% vs {interest_rate}%)",
                }

                if best_match is None or candidate_interest_min < best_match.get("interest_min", 9999):
                    best_match = dict(details)
                    best_match.update(recommendation)

    if best_match:
        issues.append("Better product available")
        state["product_recommendation"] = {
            "recommended_product_code": best_match.get("product_code"),
            "reason": best_match.get("reason", "Lower interest available"),
        }
    else:
        state["product_recommendation"] = None

    return state


def score_and_decide(state: Agent3State) -> Agent3State:
    issues = state.get("issues", [])
    policy_exceptions = state.get("policy_exceptions", [])
    pending_info = state.get("pending_info", [])

    product_ok = state.get("product_ok", False)
    loan_params_ok = state.get("loan_params_ok", False)
    esis_ok = state.get("esis_ok", False)
    near_expiry = state.get("near_expiry", False)
    has_recommendation = state.get("product_recommendation") is not None

    score = 1.0
    score -= 0.1 * len(issues)
    score -= 0.15 * len(policy_exceptions)

    if not esis_ok:
        score -= 0.2
    if not loan_params_ok:
        score -= 0.2
    if not product_ok:
        score -= 0.2
    if near_expiry:
        score -= 0.05

    score = max(0.0, min(1.0, score))

    confidence = score - (0.05 * len(pending_info))
    confidence = max(0.0, min(1.0, confidence))

    critical_pending = {"Product Code", "Mortgage Purpose", "Loan Amount", "Loan Term", "Interest Rate"}

    if any(item in critical_pending for item in pending_info):
        status = "PENDING_INFORMATION"
        summary = "Insufficient product or ESIS data to complete validation."
    elif not product_ok or not loan_params_ok or not esis_ok or len(policy_exceptions) > 0:
        status = "FAIL"
        summary = "Product not eligible or ESIS calculations outside tolerance and/or policy breaches found."
    elif has_recommendation or near_expiry:
        status = "WARNING"
        if has_recommendation:
            summary = "Selected product is valid, but a better product may be available."
        else:
            summary = "Selected product is valid, but nearing expiry."
    else:
        status = "PASS"
        summary = "Product is suitable and ESIS calculations are within tolerance."

    state["score"] = round(score, 4)
    state["confidence"] = round(confidence, 4)
    state["status"] = status
    state["summary"] = summary
    return state


def build_report(state: Agent3State) -> Agent3State:
    scope = state["scope"]

    state["product_report"] = {
        "selected_product_valid": bool(state.get("product_ok", False)),
        "selected_product_code": scope.get("product_code"),
        "near_expiry": state.get("near_expiry", False),
        "recommendation": state.get("product_recommendation"),
        "policy_exceptions": state.get("policy_exceptions", []),
        "issues": state.get("issues", []),
    }

    state["esis_report"] = {
        "calculated": state.get("esis_calc", {}),
        "differences": state.get("esis_diff", {}),
        "esis_valid": bool(state.get("esis_ok", False)),
    }

    return state


class ProductESISAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("product-esis")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=Agent3Output, summary="Run Product & ESIS Validation Agent")
        async def run(payload: Agent3Input) -> Agent3Output:
            package = payload.structured_package

            if not isinstance(package, dict):
                raise HTTPException(status_code=400, detail="structured_package must be an object")

            result = self.graph.invoke({"package": package})

            response = Agent3Output(
                application_id=package.get("application_id"),
                status=result["status"],
                score=result["score"],
                confidence_score=round(result["confidence"] * 100.0, 2),
                issues=result.get("issues", []),
                policy_exceptions=result.get("policy_exceptions", []),
                summary=result.get("summary", ""),
                validated_fields=result.get("validated_fields", []),
                product_validation_report=result.get("product_report", {}),
                esis_validation_report=result.get("esis_report", {}),
            )

            try:
                payload_to_store = response.model_dump() if hasattr(response, "model_dump") else response.dict()
                upsert_agent_result(
                    application_id=response.application_id or "unknown",
                    agent_name="product-esis",
                    result=payload_to_store,
                )
            except Exception:
                pass

            return response

    def _build_graph(self):
        graph = StateGraph(Agent3State)

        graph.add_node("extract_scope", extract_scope)
        graph.add_node("validate_product_selection", validate_product_selection)
        graph.add_node("validate_loan_parameters", validate_loan_parameters)
        graph.add_node("recalc_esis", recalc_esis)
        graph.add_node("compare_results", compare_results)
        graph.add_node("product_recommendation", product_recommendation)
        graph.add_node("score_and_decide", score_and_decide)
        graph.add_node("build_report", build_report)

        graph.set_entry_point("extract_scope")
        graph.add_edge("extract_scope", "validate_product_selection")
        graph.add_edge("validate_product_selection", "validate_loan_parameters")
        graph.add_edge("validate_loan_parameters", "recalc_esis")
        graph.add_edge("recalc_esis", "compare_results")
        graph.add_edge("compare_results", "product_recommendation")
        graph.add_edge("product_recommendation", "score_and_decide")
        graph.add_edge("score_and_decide", "build_report")
        graph.add_edge("build_report", END)

        return graph.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = ProductESISAgent()
router = agent.get_router()