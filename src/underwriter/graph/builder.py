"""LangGraph assembly: supervisor topology matching the 8-agent roster."""

from __future__ import annotations

from functools import partial
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from underwriter.agents.appetite import appetite_node
from underwriter.agents.audit import audit_node
from underwriter.agents.classifier import classifier_node
from underwriter.agents.completeness import completeness_node
from underwriter.agents.decision import decision_node, refer_node, reflect_node, reject_early_node
from underwriter.agents.enrichment import enrichment_node
from underwriter.agents.extractor import extractor_node
from underwriter.agents.intake import intake_node
from underwriter.agents.schemas import GraphDeps, LLMClient
from underwriter.bop.guidelines import load_guideline_index
from underwriter.config import Settings, get_settings
from underwriter.llm.gemini import GeminiClient
from underwriter.rules.engine import load_engine
from underwriter.state import UnderwritingState, new_underwriting_state

AppetiteRoute = Literal["reject_early", "completeness"]
CompletenessRoute = Literal["refer", "decision"]


def _bind(fn, deps: GraphDeps):
    return partial(fn, deps=deps)


def route_after_appetite(state: UnderwritingState) -> AppetiteRoute:
    if state.get("appetite_status") == "OUT_OF_APPETITE":
        return "reject_early"
    return "completeness"


def route_after_completeness(state: UnderwritingState) -> CompletenessRoute:
    if state.get("completeness_status") == "MISSING_IRRECOVERABLE":
        return "refer"
    return "decision"


def build_deps(
    *,
    settings: Settings | None = None,
    llm: GeminiClient | LLMClient | None = None,
    use_vertex: bool = False,
) -> GraphDeps:
    settings = settings or get_settings()
    client: GeminiClient | LLMClient | None = llm
    if client is None and use_vertex:
        client = GeminiClient(settings=settings)
    return GraphDeps(
        settings=settings,
        rules=load_engine(settings.rules_path, logistic_threshold=settings.logistic_threshold),
        guidelines=load_guideline_index(settings=settings),
        llm=client,
    )


def build_graph(deps: GraphDeps | None = None, *, checkpointer: MemorySaver | None = None):
    """Compile the Phase 1 underwriting graph with a local MemorySaver."""
    deps = deps or build_deps()
    saver = checkpointer or MemorySaver()
    graph = StateGraph(UnderwritingState)
    graph.add_node("intake", _bind(intake_node, deps))
    graph.add_node("classifier", _bind(classifier_node, deps))
    graph.add_node("extractor", _bind(extractor_node, deps))
    graph.add_node("enrichment", _bind(enrichment_node, deps))
    graph.add_node("appetite", _bind(appetite_node, deps))
    graph.add_node("completeness", _bind(completeness_node, deps))
    graph.add_node("decision", _bind(decision_node, deps))
    graph.add_node("reflect", _bind(reflect_node, deps))
    graph.add_node("reject_early", _bind(reject_early_node, deps))
    graph.add_node("refer", _bind(refer_node, deps))
    graph.add_node("audit", _bind(audit_node, deps))

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "classifier")
    graph.add_edge("classifier", "extractor")
    graph.add_edge("extractor", "enrichment")
    graph.add_edge("enrichment", "appetite")
    graph.add_conditional_edges(
        "appetite",
        route_after_appetite,
        {"reject_early": "reject_early", "completeness": "completeness"},
    )
    graph.add_conditional_edges(
        "completeness",
        route_after_completeness,
        {"refer": "refer", "decision": "decision"},
    )
    graph.add_edge("reject_early", "audit")
    graph.add_edge("refer", "audit")
    graph.add_edge("decision", "reflect")
    graph.add_edge("reflect", "audit")
    graph.add_edge("audit", END)
    return graph.compile(checkpointer=saver)


def run_graph(
    compiled,
    *,
    tenant_id: str,
    raw_application: dict | None = None,
    extracted_fields: dict | None = None,
    submission_id: str | None = None,
    line_of_business: str = "BOP",
) -> dict[str, Any]:
    initial = new_underwriting_state(
        tenant_id=tenant_id,
        submission_id=submission_id,
        line_of_business=line_of_business,
        raw_application=raw_application,
        extracted_fields=extracted_fields,
    )
    config = {"configurable": {"thread_id": initial["thread_id"]}}
    return compiled.invoke(initial, config=config)
