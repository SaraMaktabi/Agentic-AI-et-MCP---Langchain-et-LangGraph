# Activité Pratique N°5 — Agentic AI, LangChain, LangGraph et MCP

Ce dépôt contient une réalisation complète et cohérente du TP. Le fil conducteur est un service
après-vente (SAV) d'appareils électroniques. Le code est compatible avec Python 3.13 et utilise
`uv` pour rendre l'installation reproductible.

## Couverture du sujet

| Partie | Réalisation | Fichier principal |
|---|---|---|
| A — agent simple, mémoire et tools | `create_agent`, `InMemorySaver`, tools locaux | `src/tp_agentic_ai/langchain_demo.py` |
| A — tools prédéfinis | DuckDuckGo, Tavily et Python REPL | `src/tp_agentic_ai/langchain_demo.py` |
| A — middlewares | modèle/prompt dynamiques, erreurs, garde-fous PII, HITL | `src/tp_agentic_ai/langchain_demo.py` |
| A/B — RAG agentique | retrieve → grade → rewrite éventuel → generate | `src/tp_agentic_ai/agentic_rag.py` |
| B1 — bases LangGraph | état, nœuds, arêtes, branche conditionnelle | `src/tp_agentic_ai/langgraph_basics.py` |
| B — Studio | deux graphes exportés | `langgraph.json` |
| B — interface web | chat, mémoire de session, référence image | `streamlit_app.py` |
| C — serveur MCP | deux tools, transport Streamable HTTP | `src/tp_agentic_ai/mcp_server.py` |
| C — client MCP | `MCPAdapter` + agent LangChain | `src/tp_agentic_ai/mcp_client_agent.py` |
| C — n8n | workflow JSON importable avec MCP Client Tool | `n8n/sav_mcp_agent.json` |
| D — synthèse | orchestrateur + agents documentaire/garantie | `src/tp_agentic_ai/sav_graph.py` |

## Architecture de synthèse

```mermaid
flowchart LR
    U[Demande utilisateur] --> O[Orchestrateur LangGraph]
    O -->|documentation| AD[agent_documentaire]
    O -->|garantie| AG[agent_garantie]
    AD --> C[Client MCP]
    C -->|Streamable HTTP| M[Serveur MCP]
    M --> R[rag_multimodal / Agentic RAG]
    R --> D[(Manuels + figures)]
    AG --> T[consulter_garantie]
    T --> G[(Registre lecture seule)]
    AD --> O
    AG --> O
    O -->|final_answer présente| E[END]
```

Chaque requête reçoit exactement une catégorie. Après le traitement, l'agent spécialisé revient
vers l'orchestrateur; celui-ci termine dès que `final_answer` existe.

## 1. Installation

```powershell
uv sync --all-groups
Copy-Item .env.example .env
```

Renseigner `OPENAI_API_KEY` dans `.env`. `TAVILY_API_KEY` est facultative : si elle est absente,
le tool Tavily n'est pas ajouté, tandis que DuckDuckGo et Python REPL restent disponibles.

> Ne jamais versionner `.env`. Il est volontairement ignoré par Git.

## 2. Partie LangChain

Lancer l'agent avec mémoire (la même valeur `--thread` conserve la conversation) :

```powershell
uv run tp-agent "Quel est le prix TTC de 150 euros avec 20 pour cent de TVA ?" --thread sara-1
```

Middlewares démontrés :

- `dynamic_model` choisit le modèle rapide ou complexe selon la longueur de la conversation;
- `personalized_prompt` construit le prompt depuis `UserContext`;
- `ToolErrorMiddleware` transforme une erreur contrôlée en retour exploitable par le modèle;
- `PIIMiddleware` masque les cartes bancaires et expurge les courriels;
- `HumanInTheLoopMiddleware` interrompt `enregistrer_note` avant son exécution.

Le mode CLI désactive volontairement HITL pour rester non interactif. `build_agent()` l'active par
défaut; une application peut reprendre l'exécution avec `Command(resume=...)`.

## 3. LangGraph, RAG et Streamlit

Démo des concepts de base, sans clé API :

```powershell
uv run python main.py
```

Interface RAG :

```powershell
uv run streamlit run streamlit_app.py
```

Exemple à saisir :

```text
Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme ?
```

Dans la barre latérale, saisir `img_px200_01`. Le moteur recherche les passages, juge leur
pertinence, reformule une fois si nécessaire, puis répond avec produit, page et figure. Sans clé
OpenAI, il produit une réponse extractive; avec la clé, il réalise une génération augmentée.

### LangGraph Studio

```powershell
uv run langgraph dev
```

Si l'ancienne console Windows signale une erreur d'encodage `cp1252`, exécuter d'abord :

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

Les graphes `agentic_rag` et `sav_orchestrator` sont déclarés dans `langgraph.json`. Pour le RAG,
utiliser une entrée de cette forme :

```json
{
  "messages": [{"role": "user", "content": "Que signifie le voyant du PX-200 ?"}],
  "image_ref": "img_px200_01"
}
```

## 4. Serveur et client MCP

Terminal 1 — démarrer le serveur sur `http://127.0.0.1:8000/mcp` :

```powershell
uv run tp-mcp-server
```

Il expose exactement deux tools :

- `rechercher_manuel` retourne des passages et figures;
- `rag_multimodal` exécute le graphe RAG et retourne une réponse sourcée.

Terminal 2 — ouvrir l'Inspector officiel :

```powershell
npx -y @modelcontextprotocol/inspector
```

Choisir **Streamable HTTP**, saisir `http://127.0.0.1:8000/mcp`, puis tester les deux tools.

Tester ensuite l'agent LangChain client :

```powershell
uv run python -m tp_agentic_ai.mcp_client_agent `
  "Que signifie le voyant du PX-200 sur l'image img_px200_01 ?"
```

## 5. Agent n8n

1. Importer `n8n/sav_mcp_agent.json` dans n8n.
2. Affecter des credentials au nœud **OpenAI Chat Model**.
3. Si n8n tourne dans Docker, conserver `http://host.docker.internal:8000/mcp` et démarrer le
   serveur avec `uv run tp-mcp-server --host 0.0.0.0`.
4. Si n8n est installé directement sur la machine, remplacer l'URL par
   `http://127.0.0.1:8000/mcp`.
5. Vérifier que **Server Transport** vaut **HTTP Streamable**, puis ouvrir le chat du workflow.

Le workflow emploie le type de nœud réel `@n8n/n8n-nodes-langchain.mcpClientTool` et limite
l'agent au tool `rag_multimodal`.

## 6. Travail de synthèse SAV

Avec le serveur MCP lancé, tester les deux routes :

```powershell
uv run tp-sav "Mon imprimante PX-200 affiche un voyant clignotant. Image img_px200_01"
uv run tp-sav "Est-ce que mon imprimante est encore sous garantie ? PX200-0042"
```

Résultats attendus :

| Exemple | Catégorie | Agent |
|---|---|---|
| Voyant/image PX-200 | `documentation` | `agent_documentaire` |
| Série PX200-0042 | `garantie` | `agent_garantie` |

L'agent documentaire appelle le serveur MCP. Un repli local explicite permet néanmoins d'observer
le graphe dans Studio quand le serveur n'est pas lancé. L'agent garantie utilise uniquement
`consulter_garantie`, qui lit `data/warranties.json` sans jamais le modifier.

## 7. Tests et qualité

```powershell
uv run pytest
uv run ruff check .
```

Les tests hors ligne valident le routage LangGraph, la priorité de la référence image, la catégorie
garantie et la consultation en lecture seule. Pour une soutenance, montrer aussi une trace Studio,
un appel dans MCP Inspector, l'interface Streamlit et l'exécution du workflow n8n.

## Données de démonstration

- `data/manuals.json` : passages de manuels, pages, figures et références d'images;
- `data/warranties.json` : registre minimal de garanties en lecture seule.

Ces données sont volontairement petites pour rendre chaque décision observable. Dans une version
production, elles seraient remplacées par un vector store multimodal et un registre métier sécurisé.
