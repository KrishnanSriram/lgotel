import os
import time
from typing import TypedDict, Literal, Annotated

from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM

from telemetry import (
    TRACER,
    node_span,
    record_llm_usage,
    graph_run_counter,
    start_prometheus_server,
)


# Config
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PROMETHEUS_PORT = int(os.getenv("PROMETHEUS_PORT", "8000"))


# State schema
class PipelineState(TypedDict):
    user_input: str
    intent: str           # "factual" | "creative" | "unknown"
    node_output: str      # output from the routed branch node
    summary: str          # final summary
    error: str            # populated on failure



# LLM helper
def get_llm() -> OllamaLLM:
    return OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)


def call_llm(prompt: str, node_name: str) -> str:
    # Call Ollama and record telemetry 
    llm = get_llm()
    response: str = llm.invoke(prompt)
    # Rough token estimate: ~4 chars per token
    token_estimate = (len(prompt) + len(response)) // 4
    record_llm_usage(node_name, response, token_estimate)
    return response.strip()



# Node 1 — Intent Router
def intent_router(state: PipelineState) -> PipelineState:
    # Classify the user question as 'factual' or 'creative' 
    node = "intent_router"

    with node_span(node, {"user_input_len": len(state["user_input"])}) as span:
        prompt = (
            "Classify the following question as exactly one word: "
            "either 'factual' (asking for facts, definitions, or data) "
            "or 'creative' (asking for stories, poems, or imaginative content).\n\n"
            f"Question: {state['user_input']}\n\n"
            "Reply with ONLY one word — factual or creative."
        )
        raw = call_llm(prompt, node).lower()
        intent = "factual" if "factual" in raw else "creative" if "creative" in raw else "factual"
        span.set_attribute("classified.intent", intent)
        return {**state, "intent": intent}



# Conditional edge function
def route_by_intent(state: PipelineState) -> Literal["factual_node", "creative_node"]:
    # Return the next node name based on the classified intent 
    with TRACER.start_as_current_span("conditional_edge.route_by_intent") as span:
        intent = state.get("intent", "factual")
        span.set_attribute("routing.intent", intent)
        destination = "factual_node" if intent == "factual" else "creative_node"
        span.set_attribute("routing.destination", destination)
        print(f"[Router] Intent='{intent}' → routing to '{destination}'")
        return destination



# Node 2 — Factual Node
def factual_node(state: PipelineState) -> PipelineState:
    # Answer the question with factual, concise information 
    node = "factual_node"

    with node_span(node) as span:
        prompt = (
            "You are a knowledgeable assistant. Answer the following question "
            "with accurate, concise factual information in 3-5 sentences.\n\n"
            f"Question: {state['user_input']}"
        )
        answer = call_llm(prompt, node)
        span.set_attribute("output.length", len(answer))
        return {**state, "node_output": answer}



# Node 3 — Creative Node
def creative_node(state: PipelineState) -> PipelineState:
    # Respond to the question with a creative, imaginative answer 
    node = "creative_node"

    with node_span(node) as span:
        prompt = (
            "You are a creative storyteller. Respond to the following prompt "
            "with an imaginative, engaging response (4-6 sentences). "
            "Be vivid and original.\n\n"
            f"Prompt: {state['user_input']}"
        )
        answer = call_llm(prompt, node)
        span.set_attribute("output.length", len(answer))
        return {**state, "node_output": answer}



# Node 4 — Summarizer
def summarizer(state: PipelineState) -> PipelineState:
    # Produce a concise summary of the pipeline's output 
    node = "summarizer"

    with node_span(node) as span:
        prompt = (
            "Summarize the following response in exactly 2 sentences. "
            "Be direct and capture the key point.\n\n"
            f"Original question: {state['user_input']}\n"
            f"Response: {state['node_output']}"
        )
        summary = call_llm(prompt, node)
        span.set_attribute("summary.length", len(summary))
        return {**state, "summary": summary}



# Build the graph
def build_graph() -> StateGraph:
    graph = StateGraph(PipelineState)

    graph.add_node("intent_router", intent_router)
    graph.add_node("factual_node", factual_node)
    graph.add_node("creative_node", creative_node)
    graph.add_node("summarizer", summarizer)

    graph.set_entry_point("intent_router")

    graph.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {
            "factual_node": "factual_node",
            "creative_node": "creative_node",
        },
    )

    graph.add_edge("factual_node", "summarizer")
    graph.add_edge("creative_node", "summarizer")
    graph.add_edge("summarizer", END)

    return graph.compile()



# Runner
def run_pipeline(user_input: str) -> dict:
    # Execute the compiled graph and return the final state 
    app = build_graph()
    initial_state: PipelineState = {
        "user_input": user_input,
        "intent": "",
        "node_output": "",
        "summary": "",
        "error": "",
    }

    with TRACER.start_as_current_span("graph.run") as span:
        span.set_attribute("graph.input", user_input)
        try:
            final_state = app.invoke(initial_state)
            graph_run_counter.add(1, {"outcome": "success"})
            span.set_attribute("graph.outcome", "success")
            span.set_attribute("graph.intent", final_state.get("intent", ""))
            return final_state
        except Exception as exc:
            graph_run_counter.add(1, {"outcome": "error"})
            span.set_attribute("graph.outcome", "error")
            span.record_exception(exc)
            raise



# Entry point
if __name__ == "__main__":
    start_prometheus_server(PROMETHEUS_PORT)

    print("=" * 60)
    print(f"  LangGraph + Ollama + OpenTelemetry Pipeline")
    print(f"  Model : {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}")
    print(f"  Metrics: http://localhost:{PROMETHEUS_PORT}/metrics")
    print("=" * 60)

    questions = [
        "What is the speed of light in a vacuum?",
        "Write me a short story about a dragon who loves mathematics.",
    ]

    for q in questions:
        print(f"\n{'─'*60}")
        print(f"INPUT : {q}")
        try:
            result = run_pipeline(q)
            print(f"INTENT: {result['intent']}")
            print(f"OUTPUT: {result['node_output'][:200]}...")
            print(f"SUMARY: {result['summary']}")
        except Exception as e:
            print(f"ERROR : {e}")

    print(f"\n{'='*60}")
    print("All runs complete. Prometheus metrics still live at:")
    print(f"  http://localhost:{PROMETHEUS_PORT}/metrics")
    print("Press Ctrl+C to exit.")

    # Keep process alive so Prometheus can scrape
    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        print("\nShutting down.")