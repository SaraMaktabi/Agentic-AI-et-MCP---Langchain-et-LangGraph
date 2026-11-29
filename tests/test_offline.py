"""Tests sans reseau ni cle API pour les composants deterministes."""

from tp_agentic_ai.knowledge import search_manuals
from tp_agentic_ai.langgraph_basics import run_demo
from tp_agentic_ai.sav_graph import consulter_garantie, orchestrator


def test_langgraph_basics_routes_to_calculation() -> None:
    result = run_demo("Calcule 12 + 30")
    assert result["route"] == "calculation"
    assert result["answer"] == "Resultat : 42"


def test_multimodal_reference_prioritizes_matching_manual() -> None:
    results = search_manuals("Que signifie ce pictogramme ?", "img_px200_01")
    assert results[0]["id"] == "px200-voyant"


def test_orchestrator_routes_warranty() -> None:
    result = orchestrator({"question": "PX200-0042 est-il sous garantie ?"})
    assert result["category"] == "garantie"
    assert result["selected_agent"] == "agent_garantie"


def test_warranty_tool_is_read_only_lookup() -> None:
    result = consulter_garantie.invoke({"numero_serie": "PX200-0042"})
    assert "encore sous garantie" in result
    assert "2027-06-14" in result
