import os
import time
from typing import TypedDict, Literal

from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM

from telemetry_v2 import (
    TRACER,
    METER,
    node,
    traced,
    set_span_attrs,
    record_llm_usage,
    graph_run_counter,
    start_prometheus_server,
)

OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PROMETHEUS_PORT = int(os.getenv("PROMETHEUS_PORT", "8000"))


class PipelineState(TypedDict):
    user_input:  str
    intent:      str
    node_output: str
    summary:     str
    error:       str


def get_llm() -> OllamaLLM:
    return OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)


# Call Ollama and record token + length telemetry
def call_llm(prompt: str, node_name: str) -> str:
    response: str = get_llm().invoke(prompt)
    token_estimate = (len(prompt) + len(response)) // 4
    record_llm_usage(node_name, response, token_estimate)
    return response.strip()


# Node 1 — classify the user question as factual or creative
@node
def intent_router(state: PipelineState) -> PipelineState:
    prompt = (
        "Classify the following question as exactly one word: "
        "either 'factual' (asking for facts, definitions, or data) "
        "or 'creative' (asking for stories, poems, or imaginative content).\n\n"
        f"Question: {state['user_input']}\n\n"
        "Reply with ONLY one word — factual or creative."
    )

    raw    = call_llm(prompt, "intent_router").lower()
    intent = "factual" if "factual" in raw else "creative" if "creative" in raw else "factual"

    set_span_attrs(
        user_input_len    = len(state["user_input"]),
        classified_intent = intent,
    )

    return {**state, "intent": intent}


# Node 2 — answer the question with factual information
@node
def factual_node(state: PipelineState) -> PipelineState:
    prompt = (
        "You are a knowledgeable assistant. Answer the following question "
        "with accurate, concise factual information in 3-5 sentences.\n\n"
        f"Question: {state['user_input']}"
    )

    answer = call_llm(prompt, "factual_node")
    set_span_attrs(output_length=len(answer))

    return {**state, "node_output": answer}


# Node 3 — respond with a creative, imaginative answer
@node
def creative_node(state: PipelineState) -> PipelineState:
    prompt = (
        "You are a creative storyteller. Respond to the following prompt "
        "with an imaginative, engaging response (4-6 sentences). "
        "Be vivid and original.\n\n"
        f"Prompt: {state['user_input']}"
    )

    answer = call_llm(prompt, "creative_node")
    set_span_attrs(output_length=len(answer))

    return {**state, "node_output": answer}


# Node 4 — produce a 2-sentence summary of the pipeline output
@node
def summarizer(state: PipelineState) -> PipelineState:
    prompt = (
        "Summarize the following response in exactly 2 sentences. "
        "Be direct and capture the key point.\n\n"
        f"Original question: {state['user_input']}\n"
        f"Response: {state['node_output']}"
    )

    summary = call_llm(prompt, "summarizer")
    set_span_attrs(summary_length=len(summary))

    return {**state, "summary": summary}


# @traced only — routing decision visible in trace but not counted/timed as a node
@traced
def route_by_intent(state: PipelineState) -> Literal["factual_node", "creative_node"]:
    intent      = state.get("intent", "factual")
    destination = "factual_node" if intent == "factual" else "creative_node"

    set_span_attrs(routing_intent=intent, routing_destination=destination)
    print(f"[Router] intent='{intent}' → '{destination}'")
    return destination


def build_graph() -> StateGraph:
    graph = StateGraph(PipelineState)

    graph.add_node("intent_router", intent_router)
    graph.add_node("factual_node",  factual_node)
    graph.add_node("creative_node", creative_node)
    graph.add_node("summarizer",    summarizer)

    graph.set_entry_point("intent_router")

    graph.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {
            "factual_node":  "factual_node",
            "creative_node": "creative_node",
        },
    )

    graph.add_edge("factual_node",  "summarizer")
    graph.add_edge("creative_node", "summarizer")
    graph.add_edge("summarizer",    END)

    return graph.compile()


# graph.run span wraps the entire pipeline — kept as manual tracing since it's not a node
def run_pipeline(user_input: str) -> dict:
    app = build_graph()

    initial_state: PipelineState = {
        "user_input":  user_input,
        "intent":      "",
        "node_output": "",
        "summary":     "",
        "error":       "",
    }

    with TRACER.start_as_current_span("graph.run") as span:
        span.set_attribute("graph.input", user_input)
        try:
            final_state = app.invoke(initial_state)
            graph_run_counter.add(1, {"outcome": "success"})
            span.set_attribute("graph.outcome", "success")
            span.set_attribute("graph.intent",  final_state.get("intent", ""))
            return final_state
        except Exception as exc:
            graph_run_counter.add(1, {"outcome": "error"})
            span.set_attribute("graph.outcome", "error")
            span.record_exception(exc)
            raise


if __name__ == "__main__":
    start_prometheus_server(PROMETHEUS_PORT)

    print("=" * 60)
    print("  LangGraph + Ollama + OTel  (decorator edition)")
    print(f"  Model  : {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}")
    print(f"  Metrics: http://localhost:{PROMETHEUS_PORT}/metrics")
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
            print(f"INTENT: {result['intent']}")
            print(f"OUTPUT: {result['node_output'][:200]}...")
            print(f"SUMARY: {result['summary']}")
        except Exception as e:
            print(f"ERROR : {e}")

    print(f"\n{'=' * 60}")
    print("Done. Metrics live at:")
    print(f"  http://localhost:{PROMETHEUS_PORT}/metrics")
    print("Press Ctrl+C to exit.")

    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        print("\nShutting down.")