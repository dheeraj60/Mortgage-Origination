from io import BytesIO
from typing import Any, Dict, List, Literal, Optional, TypedDict

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel
from langgraph.graph import END, StateGraph

from agents.base_agent import AgentBase
from services.chroma_service import upsert_application_in_chroma


HEADER_NORMALIZATION_MAP = {
    "Underwrtier": "Underwriter",
    "Prooerty Purpose": "Property Purpose",
    "Property Consturction": "Property Construction",
    "Affodrability Result": "Affordability Result",
    "Name ": "Name",
    "Property EPC ": "Property EPC",
    "Loan Amount ": "Loan Amount",
    "Decision ": "Decision",
}

REQUIRED_HEADERS = [
    "Application ID",
    "Name",
    "Property Address",
    "Product Code",
    "Loan Amount",
    "Property Value",
]

MANDATORY_FIELDS = [
    "Application ID",
    "Name",
    "Property Address",
    "Product Code",
    "Loan Amount",
    "Property Value",
]

MANDATORY_DOCS = [
    "Passport",
    "Payslips",
    "Bank Statements",
    "Address Proof",
]


class AgentOutput(BaseModel):
    application_id: str | None
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    completeness_score: float
    consistency_score: float
    data_quality_score: float
    missing_data: List[str]
    duplicate_records: List[str]
    inconsistencies: List[str]
    structured_package: Dict[str, Any]


class BatchAgentOutput(BaseModel):
    total_records: int
    processed_records: int
    results: List[AgentOutput]


class AgentState(TypedDict, total=False):
    raw: Dict[str, Any]
    normalized: Dict[str, Any]
    missing: List[str]
    duplicates: List[str]
    inconsistencies: List[str]
    completeness: float
    consistency: float
    dq_score: float
    status: str
    package: Dict[str, Any]


def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    normalized_columns = []

    for col in df.columns:
        clean_col = str(col).strip()
        clean_col = " ".join(clean_col.split())
        clean_col = HEADER_NORMALIZATION_MAP.get(clean_col, clean_col)
        normalized_columns.append(clean_col)

    df.columns = normalized_columns
    return df


def verify_required_headers(df: pd.DataFrame) -> List[str]:
    return [header for header in REQUIRED_HEADERS if header not in df.columns]


def as_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        if isinstance(value, float) and pd.isna(value):
            return None
        if isinstance(value, (int, float)):
            return float(value)

        cleaned = str(value).strip().replace(",", "")
        if cleaned == "":
            return None

        return float(cleaned)
    except Exception:
        return None


def as_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None

    cleaned = str(value).strip()
    return cleaned if cleaned else None


def truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False

    return str(value).strip().lower() in {"yes", "true", "1", "uploaded", "pass"}


def clean_row(row: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}

    for key, value in row.items():
        if isinstance(value, float) and pd.isna(value):
            cleaned[key] = None
        else:
            cleaned[key] = value

    return cleaned


def collect_data(state: AgentState) -> AgentState:
    state["raw"] = state.get("raw", {})
    return state


def consolidate_info(state: AgentState) -> AgentState:
    raw = state["raw"]

    normalized = {
        "application_id": as_str(raw.get("Application ID")),
        "application_status": as_str(raw.get("Application Status")),
        "submission_date": as_str(raw.get("Submission Date")),
        "mortgage_purpose": as_str(raw.get("Mortgage Purpose")),
        "journey_type": as_str(raw.get("Journey Type")),
        "number_of_applicants": raw.get("Number of Applicants"),
        "case_owner": as_str(raw.get("Case Owner")),
        "underwriter": as_str(raw.get("Underwriter")),
        "applicant_profile": {
            "name": as_str(raw.get("Name")),
            "dob": as_str(raw.get("DOB")),
            "age": as_float(raw.get("Age")),
            "employment": as_str(raw.get("Employment")),
            "employer": as_str(raw.get("Employer")),
            "annual_income": as_float(raw.get("Annual Income")),
            "bonus": as_float(raw.get("Bonus")),
            "existing_loan": as_float(raw.get("Existing Loan")),
            "existing_credit_card": as_float(raw.get("Existing Credit Card")),
            "expenditure": as_float(raw.get("Expenditure")),
        },
        "property_profile": {
            "address": as_str(raw.get("Property Address")),
            "purchase_price": as_float(raw.get("Purchase Price")),
            "property_value": as_float(raw.get("Property Value")),
            "property_type": as_str(raw.get("Property Type")),
            "property_construction": as_str(raw.get("Property Construction")),
            "property_epc": as_str(raw.get("Property EPC")),
            "property_tenure": as_str(raw.get("Property Tenure")),
            "property_purpose": as_str(raw.get("Property Purpose")),
            "property_located_in_uk": as_str(raw.get("Property Located in UK")),
        },
        "financial_profile": {
            "loan_amount": as_float(raw.get("Loan Amount")),
            "deposit": as_float(raw.get("Deposit")),
            "ltv": as_float(raw.get("LTV")),
            "loan_term": as_float(raw.get("Loan Term")),
            "monthly_payment": as_float(raw.get("Monthly Payment")),
            "gross_income": as_float(raw.get("Gross Income")),
            "net_income": as_float(raw.get("Net Income")),
            "disposable_income": as_float(raw.get("Disposable Income")),
            "lti": as_float(raw.get("LTI")),
            "dti": as_float(raw.get("DTI")),
            "stress_payment": as_float(raw.get("Stress Payment")),
            "affordability_result": as_str(raw.get("Affordability Result")),
        },
        "product_profile": {
            "product_code": as_str(raw.get("Product Code")),
            "product_name": as_str(raw.get("Product Name")),
            "interest_rate": as_float(raw.get("Interest Rate")),
            "product_fee": as_float(raw.get("Product Fee")),
            "erc": as_str(raw.get("ERC")),
            "product_expiry": as_str(raw.get("Product Expiry")),
            "aprc": as_float(raw.get("APRC")),
            "total_repayment": as_float(raw.get("Total Repayment")),
            "initial_monthly_payment": as_float(raw.get("Initial Monthly Payment")),
            "reversion_rate": as_float(raw.get("Reversion Rate")),
            "esis_generated": as_str(raw.get("ESIS Generated")),
        },
        "documents": {
            "passport": truthy(raw.get("Passport")),
            "payslips": truthy(raw.get("Payslips")),
            "bank_statements": truthy(raw.get("Bank Statements")),
            "address_proof": truthy(raw.get("Address Proof")),
            "p60": truthy(raw.get("P60")),
            "sa302": truthy(raw.get("SA302")),
        },
        "external_reports": {
            "cra_report": {
                "provider": as_str(raw.get("CRA provider")),
                "credit_score": as_float(raw.get("Credit Score")),
                "defaults": as_float(raw.get("Defaults")),
                "ccjs": as_float(raw.get("CCJs")),
                "bankruptcy": as_str(raw.get("Bankruptcy")),
                "fraud_alert": as_str(raw.get("Fraud Alert")),
                "dip_decision": as_str(raw.get("DIP Decision")),
            },
            "avm_report": {
                "provider": as_str(raw.get("AVM Provider")),
                "avm_value": as_float(raw.get("AVM Value")),
                "confidence_score": as_str(raw.get("Confidence Score")),
                "physical_valuation": as_str(raw.get("Physical Valuation")),
                "property_risk": as_str(raw.get("Property Risk")),
            },
        },
        "solicitor_profile": as_str(raw.get("Solicitor Profile")),
        "direct_debit_information": as_str(raw.get("Direct Debit Information")),
        "underwriter_notes": as_str(raw.get("Notes")),
        "system_decision": as_str(raw.get("Decision")),
        "decision_date": as_str(raw.get("Decision Date")),
    }

    state["normalized"] = normalized
    return state


def validate_structure(state: AgentState) -> AgentState:
    raw = state["raw"]
    normalized = state["normalized"]

    missing: List[str] = []
    duplicates: List[str] = []
    inconsistencies: List[str] = []

    for field in MANDATORY_FIELDS:
        value = raw.get(field)
        if value is None or str(value).strip() == "":
            missing.append(field)

    docs = normalized["documents"]
    for doc in MANDATORY_DOCS:
        key = doc.lower().replace(" ", "_")
        if not docs.get(key, False):
            missing.append(f"Document: {doc}")

    loan_amount = normalized["financial_profile"]["loan_amount"]
    property_value = normalized["property_profile"]["property_value"]
    reported_ltv = normalized["financial_profile"]["ltv"]

    if loan_amount is not None and property_value not in (None, 0) and reported_ltv is not None:
        expected_ltv = loan_amount / property_value
        normalized_ltv = reported_ltv if reported_ltv <= 1 else reported_ltv / 100
        if abs(expected_ltv - normalized_ltv) > 0.05:
            inconsistencies.append("LTV inconsistent with Loan Amount and Property Value")

    state["missing"] = missing
    state["duplicates"] = duplicates
    state["inconsistencies"] = inconsistencies
    return state


def data_quality_assessment(state: AgentState) -> AgentState:
    missing = state.get("missing", [])
    inconsistencies = state.get("inconsistencies", [])

    completeness = max(0.0, 1 - (len(missing) / 10))
    consistency = max(0.0, 1 - (len(inconsistencies) * 0.2))
    dq_score = round((completeness * 0.6) + (consistency * 0.4), 4)

    if any(field in missing for field in MANDATORY_FIELDS):
        status = "FAIL"
    elif any(item.startswith("Document:") for item in missing):
        status = "PENDING_INFORMATION"
    elif inconsistencies or dq_score < 0.85:
        status = "WARNING"
    else:
        status = "PASS"

    state["completeness"] = round(completeness, 4)
    state["consistency"] = round(consistency, 4)
    state["dq_score"] = dq_score
    state["status"] = status
    return state


def prepare_package(state: AgentState) -> AgentState:
    normalized = state["normalized"]

    state["package"] = {
        "application_id": normalized.get("application_id"),
        "application_status": normalized.get("application_status"),
        "submission_date": normalized.get("submission_date"),
        "mortgage_purpose": normalized.get("mortgage_purpose"),
        "journey_type": normalized.get("journey_type"),
        "number_of_applicants": normalized.get("number_of_applicants"),
        "case_owner": normalized.get("case_owner"),
        "underwriter": normalized.get("underwriter"),
        "applicant_profile": normalized.get("applicant_profile"),
        "property_profile": normalized.get("property_profile"),
        "financial_profile": normalized.get("financial_profile"),
        "product_profile": normalized.get("product_profile"),
        "documents": normalized.get("documents"),
        "solicitor_profile": normalized.get("solicitor_profile"),
        "direct_debit_information": normalized.get("direct_debit_information"),
        "external_reports": normalized.get("external_reports"),
        "underwriter_notes": normalized.get("underwriter_notes"),
        "system_decision": normalized.get("system_decision"),
        "decision_date": normalized.get("decision_date"),
        "validation_report": {
            "missing_data": state.get("missing", []),
            "duplicate_records": state.get("duplicates", []),
            "inconsistencies": state.get("inconsistencies", []),
            "completeness_score": state.get("completeness", 0.0),
            "consistency_score": state.get("consistency", 0.0),
            "data_quality_score": state.get("dq_score", 0.0),
            "validation_status": state.get("status", "FAIL"),
        },
    }

    return state


class ApplicationPrepAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("application-prep")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=BatchAgentOutput)
        async def run(file: UploadFile = File(...)) -> BatchAgentOutput:
            if not file.filename:
                raise HTTPException(status_code=400, detail="File name is missing")

            if not file.filename.lower().endswith((".xlsx", ".xls")):
                raise HTTPException(status_code=400, detail="Only Excel files are supported")

            content = await file.read()

            try:
                df = pd.read_excel(BytesIO(content))
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to read Excel file: {str(exc)}",
                )

            df = normalize_headers(df)

            missing_headers = verify_required_headers(df)
            if missing_headers:
                raise HTTPException(
                    status_code=400,
                    detail=f"Missing required headers: {missing_headers}",
                )

            df = df.dropna(how="all")

            if df.empty:
                raise HTTPException(
                    status_code=400,
                    detail="Excel file contains no usable rows",
                )

            results: List[AgentOutput] = []

            for _, row in df.iterrows():
                row_data = clean_row(row.to_dict())
                result = self.graph.invoke({"raw": row_data})
                validation = result["package"]["validation_report"]

                try:
                    _ = upsert_application_in_chroma(result["package"])
                except Exception:
                    pass

                results.append(
                    AgentOutput(
                        application_id=result["package"].get("application_id"),
                        status=result["status"],
                        completeness_score=validation["completeness_score"],
                        consistency_score=validation["consistency_score"],
                        data_quality_score=validation["data_quality_score"],
                        missing_data=validation["missing_data"],
                        duplicate_records=validation["duplicate_records"],
                        inconsistencies=validation["inconsistencies"],
                        structured_package=result["package"],
                    )
                )

            return BatchAgentOutput(
                total_records=len(df),
                processed_records=len(results),
                results=results,
            )

    def _build_graph(self):
        graph = StateGraph(AgentState)

        graph.add_node("collect_data", collect_data)
        graph.add_node("consolidate_info", consolidate_info)
        graph.add_node("validate_structure", validate_structure)
        graph.add_node("data_quality_assessment", data_quality_assessment)
        graph.add_node("prepare_package", prepare_package)

        graph.set_entry_point("collect_data")
        graph.add_edge("collect_data", "consolidate_info")
        graph.add_edge("consolidate_info", "validate_structure")
        graph.add_edge("validate_structure", "data_quality_assessment")
        graph.add_edge("data_quality_assessment", "prepare_package")
        graph.add_edge("prepare_package", END)

        return graph.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = ApplicationPrepAgent()
router = agent.get_router()