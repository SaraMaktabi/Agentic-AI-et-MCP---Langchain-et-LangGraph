"""Partie B1 : etat, noeuds, aretes et routage conditionnel LangGraph."""

from __future__ import annotations

import re
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class BasicState(TypedDict, total=False):
    question: str
    route: Literal["calculation", "conversation"]
    answer: str


def classify(state: BasicState) -> BasicState:
    has_math = bool(re.search(r"\d+\s*[+*\-/]\s*\d+", state["question"]))
    return {"route": "calculation" if has_math else "conversation"}


def calculate(state: BasicState) -> BasicState:
    match = re.search(r"(-?\d+)\s*([+*\-/])\s*(-?\d+)", state["question"])
    if not match:
        return {"answer": "Aucun calcul reconnu."}
    left, operator, right = int(match[1]), match[2], int(match[3])
    operations = {
        "+": lambda: left + right,
        "-": lambda: left - right,
        "*": lambda: left * right,
        "/": lambda: left / right,
    }
    return {"answer": f"Resultat : {operations[operator]()}"}


def converse(state: BasicState) -> BasicState:
    return {"answer": f"Message recu : {state['question']}"}


def choose_route(state: BasicState) -> str:
    return state["route"]


builder = StateGraph(BasicState)
builder.add_node("classifier", classify)
builder.add_node("calcul", calculate)
builder.add_node("conversation", converse)
builder.add_edge(START, "classifier")
builder.add_conditional_edges(
    "classifier", choose_route, {"calculation": "calcul", "conversation": "conversation"}
)
builder.add_edge("calcul", END)
builder.add_edge("conversation", END)
basic_graph = builder.compile()


def run_demo(question: str) -> BasicState:
    return basic_graph.invoke({"question": question})
