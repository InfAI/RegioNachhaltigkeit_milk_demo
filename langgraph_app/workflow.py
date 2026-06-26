from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Optional, List, Dict, Any
from langgraph.checkpoint.memory import InMemorySaver
from .nodes import (
    analyze_csv_with_llm,
    check_csv,
    did_csv_pass,
    ask_for_farm_name,
    farm_lookup,
    detect_date_column,
    ask_for_date_context,
    build_sample_payloads,   # <-- new import
)
class MyState(TypedDict):
    csv_text: str
    llm_analysis: str
    is_valid: bool
    farm_name: str
    farm_id: str
    date_column: Optional[str]  # e.g. "Tag" or "Datum"
    date_context: Optional[str] # e.g. "2025-02" if Tag is only day-of-month
    date_context_prompt: Optional[str]
    date_context_hint: Optional[str]
    possible_date_columns: List[str]
    sample_payloads: List[Dict[str, Any]] # just for demo purpose     
    sample_payloads_json: str             # just for demo purpose     

def build_workflow(config):
    graph = StateGraph(MyState)  # Use dict for the state
    graph.add_node("analyze_csv", analyze_csv_with_llm(config))
    graph.add_node("check_csv", check_csv(config))
    graph.add_node("ask_for_farm_name", ask_for_farm_name)
    graph.add_node("farm_lookup", farm_lookup(config))
    graph.add_node("detect_date_column", detect_date_column(config))
    graph.add_node("ask_for_date_context", ask_for_date_context)
    graph.add_node("build_sample_payloads", build_sample_payloads(config))

    graph.add_edge(START, "check_csv")
    graph.add_conditional_edges("check_csv", did_csv_pass)
    graph.add_edge("ask_for_farm_name", "farm_lookup")
    graph.add_edge("farm_lookup", "build_sample_payloads")
    graph.add_edge("build_sample_payloads", "analyze_csv")
    graph.add_edge("analyze_csv", END)
    

    graph.add_conditional_edges(
        "check_csv",
        lambda state: "detect_date_column" if state["is_valid"] else END,
    )
    graph.add_edge("detect_date_column", "ask_for_date_context")
    graph.add_edge("ask_for_date_context", "ask_for_farm_name")

    mem = InMemorySaver()

    return graph.compile(checkpointer=mem)
