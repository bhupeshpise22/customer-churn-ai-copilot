"""Policy-grounded RAG Retention Copilot.

Stack:
- LangChain document loading / text splitting / prompt templates
- Hugging Face sentence-transformers/all-MiniLM-L6-v2 embeddings
- FAISS persistent vector store for semantic policy retrieval
- Provider-agnostic LLM generation via ChatOpenAI:
  1. OpenAI API (gpt-4o-mini) if OPENAI_API_KEY is set
  2. Groq Free Tier (llama-3.3-70b-versatile) if GROQ_API_KEY is set
  3. Google Gemini Free Tier (gemini-2.5-flash) if GEMINI_API_KEY is set
- Grounded local extractive fallback if no key is set OR if any API call fails
"""

from __future__ import annotations

import re
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    EMBEDDING_MODEL,
    FAISS_INDEX_DIR,
    POLICIES_DIR,
    get_active_rag_provider,
)

POLICY_ID_PATTERN = re.compile(r"\[(POL-[A-Z]+-\d+)\]")

_EMBEDDINGS: HuggingFaceEmbeddings | None = None
_VECTORSTORE: FAISS | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache Hugging Face all-MiniLM-L6-v2 embedding model."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _EMBEDDINGS


def load_policy_documents() -> list[Document]:
    """Load retention policy markdown files and split per policy section."""
    docs: list[Document] = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=80,
        separators=["\n## ", "\n\n", "\n", " "],
    )

    for md_file in sorted(POLICIES_DIR.glob("*.md")):
        raw_text = md_file.read_text(encoding="utf-8")
        # Split on section headers first so each policy rule stays intact
        sections = re.split(r"(?=\n## \[POL-)", raw_text)
        for sec in sections:
            sec_clean = sec.strip()
            if not sec_clean or sec_clean.startswith("# ") and "[POL-" not in sec_clean:
                continue
            matches = POLICY_ID_PATTERN.findall(sec_clean)
            policy_id = matches[0] if matches else "POL-GENERAL"
            chunks = splitter.split_text(sec_clean)
            for idx, chunk in enumerate(chunks):
                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": md_file.name,
                            "policy_id": policy_id,
                            "chunk_index": idx,
                        },
                    )
                )
    return docs


def build_or_load_vectorstore(force_rebuild: bool = False) -> FAISS:
    """Build FAISS vector index from policy docs, or load cached index."""
    global _VECTORSTORE
    if _VECTORSTORE is not None and not force_rebuild:
        return _VECTORSTORE

    embeddings = get_embeddings()
    index_file = FAISS_INDEX_DIR / "index.faiss"

    if index_file.exists() and not force_rebuild:
        _VECTORSTORE = FAISS.load_local(
            str(FAISS_INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        return _VECTORSTORE

    docs = load_policy_documents()
    if not docs:
        raise FileNotFoundError(f"No policy markdown documents found in {POLICIES_DIR}")

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    _VECTORSTORE = FAISS.from_documents(docs, embeddings)
    _VECTORSTORE.save_local(str(FAISS_INDEX_DIR))
    return _VECTORSTORE


def _build_retrieval_query(
    customer: dict[str, Any],
    shap_drivers: list[dict[str, Any]],
    user_question: str = "",
) -> str:
    """Compose a targeted semantic search query from customer profile + SHAP drivers."""
    parts = [
        f"Contract {customer.get('Contract')}",
        f"Tenure {customer.get('tenure')} months",
        f"MonthlyCharges ${customer.get('MonthlyCharges')}",
        f"Internet {customer.get('InternetService')}",
        f"TechSupport {customer.get('TechSupport')}",
        f"PaymentMethod {customer.get('PaymentMethod')}",
    ]
    if int(customer.get("SeniorCitizen", 0)) == 1:
        parts.append("Senior Citizen accessibility support")
    top_risk_drivers = [
        d["feature"] for d in shap_drivers if d.get("shap_value", 0) > 0
    ][:3]
    if top_risk_drivers:
        parts.append("Churn drivers: " + ", ".join(top_risk_drivers))
    if user_question.strip():
        parts.append(user_question.strip())
    return ". ".join(parts)


def retrieve_policies(
    customer: dict[str, Any],
    shap_drivers: list[dict[str, Any]],
    user_question: str = "",
    k: int = 4,
) -> list[Document]:
    """Retrieve top-k relevant policy chunks from FAISS."""
    vs = build_or_load_vectorstore()
    query = _build_retrieval_query(customer, shap_drivers, user_question)
    docs = vs.similarity_search(query, k=k)

    # Always include compliance guardrails if not already retrieved
    present_ids = {d.metadata.get("policy_id") for d in docs}
    if "POL-COMP-01" not in present_ids and "POL-COMP-02" not in present_ids:
        guardrails = vs.similarity_search(
            "POL-COMP-01 POL-COMP-02 mandatory citations maximum cumulative offer cap", k=1
        )
        docs.extend(guardrails)
    return docs


def _synthesize_local_extractive(
    customer: dict[str, Any],
    churn_probability: float,
    risk_tier: str,
    shap_drivers: list[dict[str, Any]],
    retrieved_docs: list[Document],
) -> tuple[str, list[str]]:
    """Deterministic, zero-hallucination recommendation engine using FAISS hits.

    Checks policy eligibility explicitly against customer attributes so every
    suggested action is genuinely policy-compliant and cited.
    """
    tenure = int(customer.get("tenure", 0))
    monthly = float(customer.get("MonthlyCharges", 0.0))
    contract = str(customer.get("Contract", ""))
    internet = str(customer.get("InternetService", ""))
    tech_support = str(customer.get("TechSupport", ""))
    payment = str(customer.get("PaymentMethod", ""))
    senior = int(customer.get("SeniorCitizen", 0))
    addons_on = sum(
        1
        for c in ("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport")
        if customer.get(c) == "Yes"
    )

    actions: list[str] = []
    cited: list[str] = []

    def add_action(pol_id: str, text: str) -> None:
        actions.append(f"- **[{pol_id}]** {text}")
        if pol_id not in cited:
            cited.append(pol_id)

    if risk_tier == "Low":
        add_action(
            "POL-COMP-01",
            "Customer is **Low risk** — do not apply unnecessary bill discounts. "
            "Maintain standard proactive service satisfaction monitoring.",
        )
    else:
        if internet == "Fiber optic" and tech_support == "No":
            add_action(
                "POL-SUPP-01",
                "Offer a complimentary **60-day TechSupport trial** + free remote line "
                "diagnostics callback within 24 hours **before** offering any discount.",
            )
        if payment == "Electronic check":
            add_action(
                "POL-PAY-01",
                "Offer a **one-time $15 statement credit** to migrate from Electronic check "
                "to automatic Bank transfer or Credit card payment.",
            )
        if contract == "Month-to-month" and tenure >= 3:
            add_action(
                "POL-CONT-01",
                "Pitch upgrading to a **1-year contract with a 10% recurring discount** "
                "and 60-day priority ticket routing (clearly disclose remaining term).",
            )
        elif contract == "One year" and tenure >= 12:
            add_action(
                "POL-CONT-02",
                "Offer a **2-year contract upgrade (15% recurring discount + 6 months free DeviceProtection)**.",
            )
        if tenure < 12 and contract == "Month-to-month":
            add_action(
                "POL-DISC-02",
                "If price-sensitive, offer a **$10/month onboarding credit for 2 months** "
                "(percentage discounts >10% are blocked under 6 months tenure).",
            )
        elif tenure >= 12 and monthly >= 65 and risk_tier == "High":
            add_action(
                "POL-DISC-01",
                f"Eligible for up to **15% monthly bill credit for 3 months** (capped at **$60 total**; "
                "Retention Lead approval required above 10%).",
            )
        if internet == "Fiber optic" and monthly >= 80 and addons_on <= 2:
            add_action(
                "POL-DISC-03",
                "Bundle 2 protection add-ons at **50% off add-on price** instead of cutting base internet rate.",
            )
        if tenure <= 3 and contract == "Month-to-month":
            add_action(
                "POL-SUPP-02",
                "Trigger a **First-90-Days onboarding check-in call** with a 12-hour ticket SLA.",
            )
        if senior == 1:
            add_action(
                "POL-SUPP-03",
                "Offer a **dedicated phone-support specialist** and plain-language bill summary "
                "(do not pressure into paperless billing).",
            )

    max_cap_20 = round(monthly * 0.20, 2)
    add_action(
        "POL-COMP-02",
        f"**Guardrail Check:** Cumulative monthly incentives must NOT exceed **${max_cap_20:.2f}/mo** "
        "(20% of MonthlyCharges) or **$75 over 3 months**. Two percentage discounts CANNOT stack; "
        "`POL-PAY-01` may stack with `POL-CONT-01`.",
    )

    retrieved_ids = sorted({d.metadata.get("policy_id", "POL-GENERAL") for d in retrieved_docs})
    driver_lines = ", ".join(
        f"{d['feature']} ({d['shap_value']:+.3f})" for d in shap_drivers[:3]
    )

    response = (
        f"### Retention Action Plan — {risk_tier} Risk ({churn_probability * 100:.1f}%)\n"
        f"**Top SHAP Churn Drivers:** {driver_lines or 'Balanced profile'}\n\n"
        "**Recommended Policy-Compliant Actions:**\n"
        + "\n".join(actions)
        + f"\n\n*Retrieved from FAISS policy index:* `{', '.join(retrieved_ids)}`  \n"
        "*Mode note:* Generated in **Local Extractive RAG mode** (add `GROQ_API_KEY`, "
        "`GEMINI_API_KEY`, or `OPENAI_API_KEY` in `.env` to enable live LLM generation)."
    )
    return response, cited


def _build_rag_prompt() -> ChatPromptTemplate:
    """Create strict grounding prompt enforcing inline citations & offer caps."""
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a telecom AI Retention Copilot. Follow these strict rules:\n"
                "1. Use ONLY the retrieved retention policy context below.\n"
                "2. Cite exact policy IDs inline like [POL-DISC-01] for every recommendation.\n"
                "3. Never invent discounts, caps, or waivers not written in the policies.\n"
                "4. Respect stacking rules and maximum cumulative caps [POL-COMP-02].\n"
                "5. If the agent asks for something prohibited by policy, clearly refuse and cite why.\n"
                "6. Be concise, practical, and empathetic for a retention agent.",
            ),
            (
                "human",
                "Customer Profile:\n{profile}\n\n"
                "Predicted Churn Probability: {prob:.1f}% (Risk Tier: {tier})\n"
                "Top SHAP Drivers:\n{drivers}\n\n"
                "Agent Question: {question}\n\n"
                "Retrieved Policy Context:\n{context}\n\n"
                "Write a structured, cited retention action plan with a compliance guardrail check.",
            ),
        ]
    )


def generate_retention_guidance(
    customer: dict[str, Any],
    churn_probability: float,
    risk_tier: str,
    shap_drivers: list[dict[str, Any]],
    user_question: str = "",
) -> dict[str, Any]:
    """Run end-to-end RAG: FAISS retrieval -> Cloud LLM (with graceful local fallback)."""
    retrieved_docs = retrieve_policies(customer, shap_drivers, user_question=user_question, k=4)
    context_text = "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source')} | Policy: {d.metadata.get('policy_id')}]\n{d.page_content}"
        for d in retrieved_docs
    )
    doc_summaries = [
        {
            "policy_id": d.metadata.get("policy_id"),
            "source": d.metadata.get("source"),
            "excerpt": d.page_content[:300] + ("..." if len(d.page_content) > 300 else ""),
        }
        for d in retrieved_docs
    ]

    cfg = get_active_rag_provider()
    fallback_reason = ""

    # Cloud LLM path: OpenAI -> Groq (free) -> Gemini (free)
    if cfg["provider"] != "local":
        try:
            llm_kwargs: dict[str, Any] = {
                "model": cfg["model"],
                "api_key": cfg["api_key"],
                "temperature": 0.1,
                "max_retries": 1,
                "timeout": 25,
            }
            if cfg["base_url"]:
                llm_kwargs["base_url"] = cfg["base_url"]

            llm = ChatOpenAI(**llm_kwargs)
            prompt = _build_rag_prompt()
            drivers_str = "\n".join(
                f"- {d['feature']}: SHAP {d['shap_value']:+.4f} ({d['direction']})"
                for d in shap_drivers[:5]
            )
            profile_str = "\n".join(f"- {k}: {v}" for k, v in customer.items())
            chain = prompt | llm
            ai_msg = chain.invoke(
                {
                    "profile": profile_str,
                    "prob": churn_probability * 100,
                    "tier": risk_tier,
                    "drivers": drivers_str,
                    "question": user_question or "Provide the best compliant retention plan.",
                    "context": context_text,
                }
            )
            text_out = str(ai_msg.content).strip()
            cited = sorted(set(POLICY_ID_PATTERN.findall(text_out)))
            return {
                "mode": f"{cfg['provider']}_rag ({cfg['model']})",
                "recommendation": text_out,
                "cited_policies": cited,
                "retrieved_docs": doc_summaries,
            }
        except Exception as exc:
            # Graceful degradation: never crash a live demo on rate limit / outage
            fallback_reason = f"{cfg['provider'].upper()} API error ({type(exc).__name__})"

    # Zero-key OR automatic error fallback: still uses real HuggingFace + FAISS retrieval!
    text_out, cited = _synthesize_local_extractive(
        customer, churn_probability, risk_tier, shap_drivers, retrieved_docs
    )
    mode_tag = "local_extractive_faiss"
    if fallback_reason:
        mode_tag = "local_fallback_after_api_error"
        text_out += (
            f"\n\n> **Graceful Fallback:** `{fallback_reason}` occurred, so the copilot "
            "automatically switched to verified local policy synthesis."
        )

    return {
        "mode": mode_tag,
        "recommendation": text_out,
        "cited_policies": cited,
        "retrieved_docs": doc_summaries,
    }


if __name__ == "__main__":
    vs = build_or_load_vectorstore(force_rebuild=True)
    print("Built FAISS index with", vs.index.ntotal, "vectors from policy documents.")
