from typing import Any, Dict, List, Literal, Optional, TypedDict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from agents.base_agent import AgentBase
from services.chroma_service import upsert_agent_result


# ---------------------------
# Policy configuration
# ---------------------------

# Mandatory evidence sets (at least one from each where applicable)
IDENTITY_DOCS = {"passport", "driving_licence", "driving_license", "national_id"}
ADDRESS_DOCS = {"address_proof", "utility_bills", "council_tax"}
INCOME_DOCS_PRIMARY = {"payslips"}
INCOME_DOCS_ALTERNATIVE = {"p60", "sa302", "tax_calculations", "employment_letter"}
FINANCIAL_DOCS = {"bank_statements"}
PROPERTY_DOCS_GOOD = {"valuation_report", "epc_certificate", "purchase_contract"}

# OCR confidence threshold
OCR_CONFIDENCE_LOW = 0.75

# Scoring knobs
ISSUE_PENALTY = 0.08
EXCEPTION_PENALTY = 0.15
MAX_ISSUE_PENALTY = 0.5
MAX_EXCEPTION_PENALTY = 0.6


# ---------------------------
# I/O Models
# ---------------------------

class Agent7Input(BaseModel):
    structured_package: Dict[str, Any] = Field(
        ...,
        description="Structured Application Package for a single application"
    )


class Agent7Output(BaseModel):
    application_id: Optional[str]
    status: Literal["PASS", "WARNING", "FAIL", "PENDING_INFORMATION"]
    score: float
    confidence_score: float
    issues: List[str]
    policy_exceptions: List[str]
    summary: str
    validated_fields: List[str]
    document_verification_report: Dict[str, Any]
    agent_name: str = "document-intelligence"


# ---------------------------
# State
# ---------------------------

class Agent7State(TypedDict, total=False):
    package: Dict[str, Any]
    scope: Dict[str, Any]
    issues: List[str]
    policy_exceptions: List[str]
    pending_info: List[str]
    validated_fields: List[str]

    # Derived
    docs_present: Dict[str, bool]
    docs_missing: List[str]
    docs_verified: List[str]
    docs_mismatched: List[str]
    duplicates_detected: bool
    altered_detected: bool
    expired_detected: bool
    ocr_low_confidence: bool
    evidence_sufficient: bool
    ai_recommendation: Literal["Proceed", "Request More Documents", "Refer for Investigation"]

    # OCR extracted (if available)
    ocr_name: Optional[str]
    ocr_address: Optional[str]
    ocr_confidence: Optional[float]
    ocr_pending: bool

    # Final
    score: float
    confidence: float
    status: str
    summary: str
    doc_report: Dict[str, Any]


# ---------------------------
# Helpers
# ---------------------------

def _truthy(x: Any) -> bool:
    if x is None:
        return False
    s = str(x).strip().lower()
    return s in {"yes", "y", "true", "1", "uploaded", "present", "provided"}


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _norm_str(x: Any) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    return s if s else None


# ---------------------------
# Graph nodes
# ---------------------------

def extract_scope(state: Agent7State) -> Agent7State:
    pkg = state.get("package", {}) or {}

    applicant = pkg.get("applicant_profile") or {}
    if isinstance(applicant, list):
        applicant = applicant[0] if applicant else {}

    prop = pkg.get("property_profile", {}) or {}
    fin = pkg.get("financial_profile", {}) or {}

    # Documents section (booleans or truthy strings)
    docs = pkg.get("documents", {}) or {}

    # OCR (if provided by upstream)
    ocr = pkg.get("ocr_results") or pkg.get("ocr") or {}
    ocr_name = _norm_str(ocr.get("name"))
    ocr_address = _norm_str(ocr.get("address"))
    ocr_confidence = _safe_float(ocr.get("confidence"))
    ocr_pending = bool(ocr.get("pending")) if isinstance(ocr, dict) else False

    # Optional pre-check flags (if upstream provides)
    documents_altered = bool(pkg.get("documents_altered", False))
    documents_expired = bool(pkg.get("documents_expired", False))
    duplicate_docs = bool(pkg.get("duplicate_documents", False))

    scope = {
        "application_id": pkg.get("application_id"),
        "applicant_name": _norm_str(applicant.get("name")),
        "applicant_address": _norm_str(prop.get("address")),
        "loan_amount": fin.get("loan_amount"),
        "deposit": fin.get("deposit"),
        # docs dict
        "documents": docs,
        # ocr
        "ocr_name": ocr_name,
        "ocr_address": ocr_address,
        "ocr_confidence": ocr_confidence,
        "ocr_pending": ocr_pending,
        # flags
        "documents_altered": documents_altered,
        "documents_expired": documents_expired,
        "duplicate_documents": duplicate_docs,
        # system outputs (optional)
        "document_checklist": pkg.get("document_checklist"),
    }

    state["scope"] = scope
    state["issues"] = []
    state["policy_exceptions"] = []
    state["pending_info"] = []
    state["validated_fields"] = []
    return state


def classify_documents(state: Agent7State) -> Agent7State:
    s = state["scope"]
    issues = state["issues"]
    pending = state["pending_info"]
    validated = state["validated_fields"]

    docs = s.get("documents", {}) or {}
    # Normalize keys to lowercase snake keys expected in sets above
    norm_docs: Dict[str, bool] = {}
    for k, v in docs.items():
        key = str(k).strip().lower().replace(" ", "_")
        norm_docs[key] = _truthy(v)

    state["docs_present"] = norm_docs

    missing: List[str] = []
    verified: List[str] = []

    # Identity: at least one must be present
    if not any(norm_docs.get(d, False) for d in IDENTITY_DOCS):
        missing.append("Identity Document")
    else:
        verified.append("Identity Document")

    # Address: at least one must be present
    if not any(norm_docs.get(d, False) for d in ADDRESS_DOCS):
        missing.append("Address Proof")
    else:
        verified.append("Address Proof")

    # Income: primary OR alternative must be present
    has_income_primary = any(norm_docs.get(d, False) for d in INCOME_DOCS_PRIMARY)
    has_income_alt = any(norm_docs.get(d, False) for d in INCOME_DOCS_ALTERNATIVE)
    if not (has_income_primary or has_income_alt):
        missing.append("Income Evidence")
    else:
        verified.append("Income Evidence")

    # Financial docs (bank statements)
    if not any(norm_docs.get(d, False) for d in FINANCIAL_DOCS):
        missing.append("Bank Statements")
    else:
        verified.append("Bank Statements")

    # Property docs: not always mandatory, but good to have
    if any(norm_docs.get(d, False) for d in PROPERTY_DOCS_GOOD):
        verified.append("Property Documents")

    state["docs_missing"] = missing
    state["docs_verified"] = verified

    # Mark validated fields when at least one doc category is satisfied
    if "Identity Document" in verified:
        validated.append("Identity Evidence")
    if "Address Proof" in verified:
        validated.append("Address Evidence")
    if "Income Evidence" in verified:
        validated.append("Income Evidence")
    if "Bank Statements" in verified:
        validated.append("Bank Statements")

    if missing:
        # If anything mandatory missing, this is at least pending or fail later
        for m in missing:
            pending.append(m)

    return state


def ocr_extract_and_validate(state: Agent7State) -> Agent7State:
    s = state["scope"]
    issues = state["issues"]
    pending = state["pending_info"]
    validated = state["validated_fields"]

    ocr_name = s.get("ocr_name")
    ocr_address = s.get("ocr_address")
    ocr_conf = s.get("ocr_confidence")
    ocr_pending = s.get("ocr_pending", False)

    state["ocr_name"] = ocr_name
    state["ocr_address"] = ocr_address
    state["ocr_confidence"] = ocr_conf
    state["ocr_low_confidence"] = False
    state["ocr_pending"] = bool(ocr_pending)

    if ocr_pending:
        pending.append("OCR processing")
    else:
        if ocr_conf is not None:
            if ocr_conf < OCR_CONFIDENCE_LOW:
                state["ocr_low_confidence"] = True
                issues.append("OCR confidence low")
            else:
                validated.append("OCR extracted")

        # Cross-checks when OCR data is available
        if ocr_name and s.get("applicant_name"):
            if ocr_name.strip().lower() != s["applicant_name"].strip().lower():
                issues.append("Name mismatch between OCR and application")
        if ocr_address and s.get("applicant_address"):
            if ocr_address.strip().lower() not in s["applicant_address"].strip().lower():
                # Partial match heuristic; address lines often vary
                issues.append("Address mismatch between OCR and application")

    return state


def authenticity_checks(state: Agent7State) -> Agent7State:
    s = state["scope"]
    issues = state["issues"]
    exceptions = state["policy_exceptions"]

    if s.get("documents_altered", False):
        issues.append("Potentially altered document detected")
        exceptions.append("Document authenticity failure")

    if s.get("documents_expired", False):
        issues.append("Expired document detected")
        exceptions.append("Document validity failure")

    if s.get("duplicate_documents", False):
        issues.append("Duplicate document uploads detected")
        # treat as issue; not necessarily exception

    state["altered_detected"] = bool(s.get("documents_altered", False))
    state["expired_detected"] = bool(s.get("documents_expired", False))
    state["duplicates_detected"] = bool(s.get("duplicate_documents", False))
    return state


def evidence_assessment(state: Agent7State) -> Agent7State:
    issues = state["issues"]
    exceptions = state["policy_exceptions"]

    missing = state.get("docs_missing", [])
    ocr_low = state.get("ocr_low_confidence", False)

    # Determine sufficiency
    if exceptions:
        sufficient = False
    elif missing:
        sufficient = False
    else:
        # No mandatory missing and no exceptions
        sufficient = True

    # Recommendation
    if exceptions:
        rec = "Refer for Investigation"
    elif missing or ocr_low:
        rec = "Request More Documents"
    else:
        rec = "Proceed"

    state["evidence_sufficient"] = sufficient
    state["ai_recommendation"] = rec  # type: ignore
    return state


def score_and_decide(state: Agent7State) -> Agent7State:
    issues = state.get("issues", [])
    exceptions = state.get("policy_exceptions", [])
    pending = state.get("pending_info", [])

    score = 1.0
    score -= min(len(issues) * ISSUE_PENALTY, MAX_ISSUE_PENALTY)
    score -= min(len(exceptions) * EXCEPTION_PENALTY, MAX_EXCEPTION_PENALTY)
    score = max(0.0, min(1.0, score))

    confidence = score - (0.05 * len(pending))
    confidence = max(0.0, min(1.0, confidence))

    # Status
    if any(p in {"Identity Document", "Address Proof", "Income Evidence", "Bank Statements", "OCR processing"} for p in pending):
        status = "PENDING_INFORMATION"
        summary = "Awaiting mandatory documents or OCR completion."
    elif exceptions:
        status = "FAIL"
        summary = "Document authenticity/validity failure or significant evidence gaps."
    elif any("mismatch" in i.lower() for i in issues) or any("ocr confidence low" in i.lower() for i in issues):
        status = "WARNING"
        summary = "Minor mismatches or low OCR confidence. Additional review or documents recommended."
    else:
        status = "PASS"
        summary = "All required documents verified and consistent with application."

    state["score"] = round(score, 4)
    state["confidence"] = round(confidence, 4)
    state["status"] = status
    state["summary"] = summary
    return state


def build_report(state: Agent7State) -> Agent7State:
    s = state["scope"]

    report = {
        "documents_verified": state.get("docs_verified", []),
        "missing_documents": state.get("docs_missing", []),
        "mismatched_information": [i for i in state.get("issues", []) if "mismatch" in i.lower()],
        "evidence_assessment": "Sufficient" if state.get("evidence_sufficient") else "Insufficient",
        "ocr": {
            "name": state.get("ocr_name"),
            "address": state.get("ocr_address"),
            "confidence": state.get("ocr_confidence"),
            "pending": state.get("ocr_pending"),
        },
        "authenticity_checks": {
            "altered_detected": state.get("altered_detected", False),
            "expired_detected": state.get("expired_detected", False),
            "duplicates_detected": state.get("duplicates_detected", False),
        },
        "ai_recommendation": state.get("ai_recommendation"),
    }

    state["doc_report"] = report
    return state


# ---------------------------
# Agent class + Router
# ---------------------------

class DocumentIntelligenceAgent(AgentBase):
    def __init__(self) -> None:
        super().__init__("document-intelligence")
        self.graph = self._build_graph()

        @self.router.post("/run", response_model=Agent7Output, summary="Run Document Intelligence & Evidence Verification Agent")
        async def run(payload: Agent7Input) -> Agent7Output:
            package = payload.structured_package
            if not isinstance(package, dict):
                raise HTTPException(status_code=400, detail="structured_package must be an object")

            out: Agent7State = self.graph.invoke({"package": package})

            response = Agent7Output(
                application_id=package.get("application_id"),
                status=out["status"],  # type: ignore
                score=out["score"],  # type: ignore
                confidence_score=round(out["confidence"] * 100.0, 2),
                issues=out.get("issues", []),  # type: ignore
                policy_exceptions=out.get("policy_exceptions", []),  # type: ignore
                summary=out.get("summary", ""),  # type: ignore
                validated_fields=out.get("validated_fields", []),  # type: ignore
                document_verification_report=out.get("doc_report", {}),  # type: ignore
            )

            # Persist result to Chroma (best-effort)
            try:
                payload_to_store = response.model_dump() if hasattr(response, "model_dump") else response.dict()
                upsert_agent_result(
                    application_id=response.application_id or "unknown",
                    agent_name="document-intelligence",
                    result=payload_to_store,
                )
            except Exception:
                pass

            return response

    def _build_graph(self):
        g = StateGraph(Agent7State)
        g.add_node("extract_scope", extract_scope)
        g.add_node("classify_documents", classify_documents)
        g.add_node("ocr_extract_and_validate", ocr_extract_and_validate)
        g.add_node("authenticity_checks", authenticity_checks)
        g.add_node("evidence_assessment", evidence_assessment)
        g.add_node("score_and_decide", score_and_decide)
        g.add_node("build_report", build_report)

        g.set_entry_point("extract_scope")
        g.add_edge("extract_scope", "classify_documents")
        g.add_edge("classify_documents", "ocr_extract_and_validate")
        g.add_edge("ocr_extract_and_validate", "authenticity_checks")
        g.add_edge("authenticity_checks", "evidence_assessment")
        g.add_edge("evidence_assessment", "score_and_decide")
        g.add_edge("score_and_decide", "build_report")
        g.add_edge("build_report", END)

        return g.compile()

    def get_router(self) -> APIRouter:
        return self.router


agent = DocumentIntelligenceAgent()
router = agent.get_router()