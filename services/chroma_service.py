# services/chroma_service.py
import os
import json
import time
import logging
from uuid import uuid4
from functools import lru_cache
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.api.models.Collection import Collection

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

# Note: We keep env lookups optional to avoid forcing changes to your .env.
# Defaults are used if variables are not set.
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
DEFAULT_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "default_collection")
AGENT_RESULTS_COLLECTION = os.getenv("AGENT_RESULTS_COLLECTION", "agent_results")

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Client and Collection helpers
# -----------------------------------------------------------------------------

@lru_cache()
def get_chroma_client() -> chromadb.PersistentClient:
    """
    Create or reuse a persistent Chroma client at CHROMA_PATH.
    """
    os.makedirs(CHROMA_PATH, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PATH)


def get_or_create_collection(collection_name: str = DEFAULT_COLLECTION_NAME) -> Collection:
    client = get_chroma_client()
    return client.get_or_create_collection(name=collection_name)


def delete_collection(collection_name: str) -> None:
    client = get_chroma_client()
    client.delete_collection(name=collection_name)


def list_collections() -> List[str]:
    client = get_chroma_client()
    cols = client.list_collections()
    # chromadb can return list of objects; extract name for each
    names: List[str] = []
    for c in cols:
        try:
            # Chroma >= 0.5 usually returns a Collection object with .name
            names.append(getattr(c, "name", str(c)))
        except Exception:
            names.append(str(c))
    return names


# -----------------------------------------------------------------------------
# Application package indexing (from Agent 1)
# -----------------------------------------------------------------------------

def build_application_document(package: Dict[str, Any]) -> (str, str, Dict[str, Any]):
    """
    Build a text document and metadata from a structured application package.
    Returns (id, document_text, metadata).
    """
    app_id = package.get("application_id") or str(uuid4())

    # Applicant can be a list or dict depending on Agent 1 normalization
    applicant = package.get("applicant_profile") or {}
    if isinstance(applicant, list):
        primary = applicant[0] if applicant else {}
    elif isinstance(applicant, dict):
        primary = applicant
    else:
        primary = {}

    prop = package.get("property_profile") or {}
    fin = package.get("financial_profile") or {}
    prod = package.get("product_profile") or {}
    val = package.get("validation_report") or {}

    # Normalize key fields for the text document
    lines: List[str] = []
    lines.append(f"Application ID: {app_id}")
    lines.append(f"Applicant: {primary.get('name')}")
    lines.append(f"Employment: {primary.get('employment')}")
    lines.append(f"Property Address: {prop.get('address')}")
    lines.append(f"Property Value: {prop.get('value') or prop.get('property_value')}")
    lines.append(f"Loan Amount: {fin.get('loan_amount')}")
    lines.append(f"LTV: {fin.get('ltv')}")
    lines.append(f"Product Code: {prod.get('code') or prod.get('product_code')}")
    lines.append(f"Interest Rate: {prod.get('interest_rate')}")
    lines.append(f"Validation Status: {val.get('status') or val.get('validation_status')}")
    notes = package.get("underwriter_notes")
    if notes:
        lines.append(f"Notes: {notes}")

    document_text = "\n".join([str(x) for x in lines if x is not None])

    metadata = {
        "application_id": app_id,
        "status": package.get("application_status"),
        "journey_type": package.get("journey_type"),
        "mortgage_purpose": package.get("mortgage_purpose"),
        "product_code": prod.get("code") or prod.get("product_code"),
        "property_address": prop.get("address"),
        "type": "application_package",
    }
    return app_id, document_text, metadata


def upsert_application_in_chroma(
    package: Dict[str, Any],
    collection_name: str = DEFAULT_COLLECTION_NAME
) -> bool:
    """
    Upsert a structured application package (Agent 1 output) into a Chroma collection.
    Stores a text representation with metadata. Embeds using get_embeddings() if available.
    """
    client = get_chroma_client()
    coll = client.get_or_create_collection(name=collection_name)

    app_id, content, metadata = build_application_document(package)

    # Lazy import embeddings to avoid any circular import risks
    try:
        from services.llm_service import get_embeddings
        embeddings = get_embeddings().embed_documents([content])
    except Exception as exc:
        logger.warning("Embedding failed or unavailable for application %s: %s. Storing without embeddings.", app_id, exc)
        embeddings = None

    try:
        if embeddings is not None:
            coll.add(ids=[app_id], documents=[content], metadatas=[metadata], embeddings=embeddings)
        else:
            coll.add(ids=[app_id], documents=[content], metadatas=[metadata])
        return True
    except Exception as exc:
        # If already exists, update instead
        try:
            if embeddings is not None:
                coll.update(ids=[app_id], documents=[content], metadatas=[metadata], embeddings=embeddings)
            else:
                coll.update(ids=[app_id], documents=[content], metadatas=[metadata])
            return True
        except Exception as exc2:
            logger.error("Failed to add/update application %s in Chroma: %s", app_id, exc2)
            return False


# -----------------------------------------------------------------------------
# Agent results storage (Agents 2–7)
# -----------------------------------------------------------------------------

def _result_id(application_id: str, agent_name: str) -> str:
    return f"{application_id}::{agent_name}"


def upsert_agent_result(
    application_id: str,
    agent_name: str,
    result: Dict[str, Any],
    collection_name: str = AGENT_RESULTS_COLLECTION,
) -> bool:
    """
    Store an agent's validation result for an application in Chroma.
    - id: application_id::agent_name
    - document: JSON string of the full result (for exact retrieval)
    - metadata: application_id, agent_name, status, score, confidence, summary, ts
    - embeddings: based on a short summary (dummy embeddings used if provider not configured)
    """
    client = get_chroma_client()
    coll = client.get_or_create_collection(name=collection_name)

    doc_id = _result_id(application_id, agent_name)

    status = result.get("status")
    score = result.get("score")
    confidence = result.get("confidence_score") or result.get("confidence")
    summary = result.get("summary", "")

    summary_text = f"application_id={application_id}; agent={agent_name}; status={status}; score={score}; confidence={confidence}; summary={summary}"

    try:
        document_text = json.dumps(result, ensure_ascii=False)
    except Exception:
        document_text = str(result)

    metadata = {
        "application_id": application_id,
        "agent_name": agent_name,
        "status": status,
        "score": score,
        "confidence": confidence,
        "summary": summary,
        "ts": int(time.time()),
        "type": "agent_result",
    }

    # Lazy import embeddings
    embeddings = None
    try:
        from services.llm_service import get_embeddings
        embeddings = get_embeddings().embed_documents([summary_text])
    except Exception as exc:
        logger.warning("Embedding unavailable for agent result (%s, %s): %s. Storing without embeddings.",
                       application_id, agent_name, exc)

    try:
        if embeddings is not None:
            coll.add(ids=[doc_id], documents=[document_text], metadatas=[metadata], embeddings=embeddings)
        else:
            coll.add(ids=[doc_id], documents=[document_text], metadatas=[metadata])
        return True
    except Exception:
        # Update if exists
        try:
            if embeddings is not None:
                coll.update(ids=[doc_id], documents=[document_text], metadatas=[metadata], embeddings=embeddings)
            else:
                coll.update(ids=[doc_id], documents=[document_text], metadatas=[metadata])
            return True
        except Exception as exc2:
            logger.error("Failed to add/update agent result %s in Chroma: %s", doc_id, exc2)
            return False


def get_agent_result(
    application_id: str,
    agent_name: str,
    collection_name: str = AGENT_RESULTS_COLLECTION,
) -> Optional[Dict[str, Any]]:
    """
    Retrieve a stored agent result (Agents 2–7) by application_id and agent_name.
    Returns parsed JSON if the stored document is JSON; otherwise a wrapper with raw text.
    """
    client = get_chroma_client()
    coll = client.get_or_create_collection(name=collection_name)
    doc_id = _result_id(application_id, agent_name)

    try:
        out = coll.get(ids=[doc_id])
    except Exception:
        return None

    if not out or not out.get("documents"):
        return None

    doc_list = out.get("documents") or []
    meta_list = out.get("metadatas") or []
    if not doc_list:
        return None

    doc_text = doc_list[0]
    meta = meta_list[0] if meta_list else {}
    try:
        return json.loads(doc_text)
    except Exception:
        return {"raw_document": doc_text, "metadata": meta}


def list_agent_results_for_application(
    application_id: str,
    collection_name: str = AGENT_RESULTS_COLLECTION,
) -> Dict[str, Dict[str, Any]]:
    """
    Return all agent results for a given application_id as a mapping:
      agent_name -> parsed result (if JSON) or wrapper with raw text.
    """
    client = get_chroma_client()
    coll = client.get_or_create_collection(name=collection_name)

    try:
        out = coll.get(where={"application_id": application_id})
    except Exception:
        return {}

    ids = out.get("ids") or []
    docs = out.get("documents") or []
    metas = out.get("metadatas") or []

    if not ids or not docs:
        return {}

    results: Dict[str, Dict[str, Any]] = {}
    for i, doc in enumerate(docs):
        meta = metas[i] if i < len(metas) else {}
        agent = meta.get("agent_name", "unknown")
        try:
            results[agent] = json.loads(doc)
        except Exception:
            results[agent] = {"raw_document": doc, "metadata": meta}
    return results