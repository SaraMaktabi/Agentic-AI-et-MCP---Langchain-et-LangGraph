"""Partie A : agent LangChain, memoire, tools et middlewares."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from functools import lru_cache

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    PIIMiddleware,
    ToolErrorMiddleware,
    dynamic_prompt,
    wrap_model_call,
)
from langchain.chat_models import init_chat_model
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_experimental.tools import PythonREPLTool
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import InMemorySaver

from tp_agentic_ai.config import model_name


@dataclass
class UserContext:
    """Contexte injecte a l'execution, distinct de la memoire des messages."""

    user_name: str = "etudiant"
    language: str = "fr"


@tool
def calculer_prix_ttc(prix_ht: float, taux: float = 0.2) -> float:
    """Calcule un prix TTC a partir du prix HT et du taux de TVA."""
    if prix_ht < 0 or taux < 0:
        raise ValueError("Le prix et le taux doivent etre positifs.")
    return round(prix_ht * (1 + taux), 2)


@tool
def enregistrer_note(note: str) -> str:
    """Simule l'enregistrement d'une note; une validation humaine est requise."""
    return f"Note validee : {note}"


@dynamic_prompt
def personalized_prompt(request) -> str:
    context = request.runtime.context
    name = getattr(context, "user_name", "utilisateur")
    language = getattr(context, "language", "fr")
    return (
        f"Tu aides {name}. Reponds dans la langue '{language}', de facon concise. "
        "Utilise un outil quand il apporte une information verifiable. "
        "N'invente jamais le resultat d'un outil."
    )


@lru_cache(maxsize=2)
def _model(complex_task: bool = False):
    """Initialise le client seulement au lancement effectif de l'agent."""
    return init_chat_model(model_name(complex_task=complex_task))


@wrap_model_call
def dynamic_model(request, handler):
    """Choisit un modele plus puissant quand la conversation devient complexe."""
    message_count = len(request.state.get("messages", []))
    selected = _model(complex_task=message_count > 8)
    return handler(request.override(model=selected))


def _tool_error(exc: Exception, request) -> str:
    name = request.tool_call.get("name", "outil")
    return f"L'outil {name} a echoue ({type(exc).__name__}). Corrige les arguments ou essaie autrement."


def predefined_tools() -> list:
    """Instancie les trois tools imposes par l'enonce."""
    tools = [DuckDuckGoSearchRun(), PythonREPLTool()]
    if os.getenv("TAVILY_API_KEY"):
        tools.append(TavilySearch(max_results=3))
    return tools


def build_agent(*, with_hitl: bool = True):
    """Construit l'agent complet avec memoire de conversation."""
    middleware = [
        dynamic_model,
        personalized_prompt,
        ToolErrorMiddleware(on_error=_tool_error),
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
    ]
    if with_hitl:
        middleware.append(
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "enregistrer_note": {
                        "allowed_decisions": ["approve", "edit", "reject"],
                        "description": "Verifier la note avant son enregistrement.",
                    }
                }
            )
        )
    return create_agent(
        model=_model(),
        tools=[calculer_prix_ttc, enregistrer_note, *predefined_tools()],
        middleware=middleware,
        context_schema=UserContext,
        checkpointer=InMemorySaver(),
        name="agent_langchain_tp",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent LangChain du TP")
    parser.add_argument("question", nargs="*", default=["Quel est le prix TTC de 100 euros ?"])
    parser.add_argument("--thread", default="demo-1", help="Identifiant de memoire")
    args = parser.parse_args()
    agent = build_agent(with_hitl=False)
    result = agent.invoke(
        {"messages": [{"role": "user", "content": " ".join(args.question)}]},
        {"configurable": {"thread_id": args.thread}},
        context=UserContext(user_name="Sara"),
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
