"""
pipeline_clean.py
=================
A plain LangGraph pipeline — no telemetry, no OTel, no Prometheus.

Graph structure
───────────────
                 ┌──────────────────┐
                 │   intent_router  │  Node 1 — classify the user question
                 └────────┬─────────┘
                          │
              ┌───────────┴───────────┐
              │  conditional edge     │
              │  route_by_intent()    │
              └──┬──────────┬─────────┘
                 │          │
          intent=factual  intent=creative
                 │          │
     ┌───────────▼──┐  ┌────▼──────────────┐
     │ factual_node │  │ creative_node      │  Nodes 2 & 3
     └───────────┬──┘  └────┬──────────────┘
                 │          │
                 └────┬─────┘
                      │
              ┌───────▼───────┐
              │  summarizer   │  Node 4
              └───────────────┘
"""

import os
from typing import TypedDict, Literal

from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


# ──────────────────────────────────────────────
# State schema
# ──────────────────────────────────────────────
class PipelineState(TypedDict):
    user_input: str
    intent: str       # "factual" | "creative"
    node_output: str  # output from whichever branch ran
    summary: str      # final 2-sentence summary
    error: str        # populated on failure


# ──────────────────────────────────────────────
# LLM helper
# ──────────────────────────────────────────────
def get_llm() -> OllamaLLM:
    return OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)


def call_llm(prompt: str) -> str:
    """Call Ollama and return the response string."""
    llm = get_llm()
    response: str = llm.invoke(prompt)
    return response.strip()


# ──────────────────────────────────────────────
# Node 1 — Intent Router
# ──────────────────────────────────────────────
def intent_router(state: PipelineState) -> PipelineState:
    """Classify the user question as 'factual' or 'creative'."""
    print(f"\n[intent_router] Input: {state['user_input']}")

    prompt = (
        "Classify the following question as exactly one word: "
        "either 'factual' (asking for facts, definitions, or data) "
        "or 'creative' (asking for stories, poems, or imaginative content).\n\n"
        f"Question: {state['user_input']}\n\n"
        "Reply with ONLY one word — factual or creative."
    )

    raw = call_llm(prompt).lower()
    intent = "factual" if "factual" in raw else "creative" if "creative" in raw else "factual"

    print(f"[intent_router] Classified as: {intent}")
    return {**state, "intent": intent}


# ──────────────────────────────────────────────
# Conditional edge function
# ──────────────────────────────────────────────
def route_by_intent(state: PipelineState) -> Literal["factual_node", "creative_node"]:
    """Read the intent from state and return the next node name."""
    intent = state.get("intent", "factual")
    destination = "factual_node" if intent == "factual" else "creative_node"
    print(f"\n[conditional edge] intent='{intent}' → going to '{destination}'")
    return destination


# ──────────────────────────────────────────────
# Node 2 — Factual Node
# ──────────────────────────────────────────────
def factual_node(state: PipelineState) -> PipelineState:
    """Answer the question with factual, concise information."""
    print(f"\n[factual_node] Answering factually...")

    prompt = (
        "You are a knowledgeable assistant. Answer the following question "
        "with accurate, concise factual information in 3-5 sentences.\n\n"
        f"Question: {state['user_input']}"
    )

    answer = call_llm(prompt)
    print(f"[factual_node] Done. Response length: {len(answer)} chars")
    return {**state, "node_output": answer}


# ──────────────────────────────────────────────
# Node 3 — Creative Node
# ──────────────────────────────────────────────
def creative_node(state: PipelineState) -> PipelineState:
    """Respond to the question with a creative, imaginative answer."""
    print(f"\n[creative_node] Writing creatively...")

    prompt = (
        "You are a creative storyteller. Respond to the following prompt "
        "with an imaginative, engaging response (4-6 sentences). "
        "Be vivid and original.\n\n"
        f"Prompt: {state['user_input']}"
    )

    answer = call_llm(prompt)
    print(f"[creative_node] Done. Response length: {len(answer)} chars")
    return {**state, "node_output": answer}


# ──────────────────────────────────────────────
# Node 4 — Summarizer
# ──────────────────────────────────────────────
def summarizer(state: PipelineState) -> PipelineState:
    """Produce a concise 2-sentence summary of the pipeline's output."""
    print(f"\n[summarizer] Summarising...")

    prompt = (
        "Summarize the following response in exactly 2 sentences. "
        "Be direct and capture the key point.\n\n"
        f"Original question: {state['user_input']}\n"
        f"Response: {state['node_output']}"
    )

    summary = call_llm(prompt)
    print(f"[summarizer] Done.")
    return {**state, "summary": summary}


# ──────────────────────────────────────────────
# Build the graph
# ──────────────────────────────────────────────
def build_graph() -> StateGraph:
    graph = StateGraph(PipelineState)

    # Register nodes
    graph.add_node("intent_router", intent_router)
    graph.add_node("factual_node", factual_node)
    graph.add_node("creative_node", creative_node)
    graph.add_node("summarizer", summarizer)

    # Entry point
    graph.set_entry_point("intent_router")

    # Conditional edge: intent_router → factual_node OR creative_node
    graph.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {
            "factual_node": "factual_node",
            "creative_node": "creative_node",
        },
    )

    # Both branches converge at summarizer
    graph.add_edge("factual_node", "summarizer")
    graph.add_edge("creative_node", "summarizer")
    graph.add_edge("summarizer", END)

    return graph.compile()


# ──────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────
def run_pipeline(user_input: str) -> dict:
    """Execute the compiled graph and return the final state."""
    app = build_graph()

    initial_state: PipelineState = {
        "user_input": user_input,
        "intent": "",
        "node_output": "",
        "summary": "",
        "error": "",
    }

    return app.invoke(initial_state)


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(f"  LangGraph + Ollama  (no telemetry)")
    print(f"  Model : {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}")
    print("=" * 60)

    questions = [
        "What is the speed of light in a vacuum?",
        "Write me a short story about a dragon who loves mathematics.",
    ]

    for q in questions:
        print(f"\n{'─' * 60}")
        print(f"INPUT : {q}")

        try:
            result = run_pipeline(q)
            print(f"\nINTENT : {result['intent']}")
            print(f"OUTPUT : {result['node_output'][:300]}...")
            print(f"SUMMARY: {result['summary']}")
        except Exception as e:
            print(f"ERROR  : {e}")

    print(f"\n{'=' * 60}")
    print("Done.")

