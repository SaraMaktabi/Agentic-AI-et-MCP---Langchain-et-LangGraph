"""Point d'entree minimal du TP."""

from tp_agentic_ai.langgraph_basics import run_demo


def main() -> None:
    """Execute la demonstration LangGraph sans cle API."""
    result = run_demo("Calcule 12 + 30")
    print(result["answer"])


if __name__ == "__main__":
    main()
