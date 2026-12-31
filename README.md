# DocQA Agent (LangGraph)

A document question-answering agent built with [LangGraph](https://langchain-ai.github.io/langgraph/).
It answers questions from local text documents, cites the exact document chunk
behind every answer, remembers the conversation per thread, and says plainly
when the documents do not cover a question instead of inventing an answer.

Built as part of a 30-day portfolio challenge, Nov–Dec 2026.

## How it works

The agent is a real LangGraph `StateGraph`:

```
classify ── greeting ───────────────┐
         ── tool (list/stats/calc) ─┤
         ── retrieve ── grade ── answer ────┤
                           └── fallback ────┤
                                            ▼
                                         remember ── END
```

- **classify** routes the question: greeting, a tool request (list documents,
  document stats, a calculation), or a document question. Short follow-ups
  such as "What about on Sunday?" are expanded with the previous question.
- **retrieve** searches overlapping document chunks with BM25, implemented
  with the standard library only — no embedding model, no extra dependency.
- **grade** keeps only chunks that match enough of the question. Weak matches
  go to the fallback instead of grounding an answer.
- **answer** asks the chat model to answer from the retrieved excerpts only,
  citing each fact like `[library-guide.md#chunk-1]`, and appends a Sources
  line listing every chunk used.
- **fallback** replies that the documents do not cover the question.
- **remember** stores the turn in graph state. State is checkpointed with
  LangGraph's `MemorySaver` per `thread_id`, so follow-ups work on one thread
  and a different thread starts clean.

Tools the agent can call: `search_documents`, `list_documents`,
`document_stats` and a safe `calculator` (arithmetic parsed with `ast`,
never `eval`).

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m docqa_agent demo
```

The demo runs seeded questions against three generic sample documents (a
library guide, a course handbook and travel notes) shipped in
`docqa_agent/sample_documents/`.

Ask your own question, or point the agent at your own documents:

```bash
python -m docqa_agent ask "What is the fine for a late book?"
python -m docqa_agent --docs ./my-documents ask "When does the office open?"
python -m docqa_agent list
python -m docqa_agent stats
python -m docqa_agent chat
```

Only `.md` and `.txt` files are read. Documents are split into overlapping
chunks (700 characters, 120 characters of overlap by default).

Use it from Python:

```python
from docqa_agent import DocQAAgent

agent = DocQAAgent()
print(agent.ask("How many books can a member borrow?").answer)
print(agent.ask("What about renewals?", thread_id="demo").answer)
```

## Models: free API key, or the built-in mock

No API key is required. With no key set, the agent uses a built-in
deterministic mock chat model that answers extractively from the retrieved
excerpts. That is how the test suite and the seeded demo run, and it proves
the graph flow, retrieval, citations and memory — it does **not** prove real
model answer quality. Live testing needs a free key.

To use a real model, set **one** of these environment variables (never commit
a key; see `.env.example` for placeholder names only) and install that
provider's optional package:

| Provider | Environment variable | Install | Free signup |
| --- | --- | --- | --- |
| Google Gemini | `GOOGLE_API_KEY` | `pip install langchain-google-genai` | https://aistudio.google.com/apikey |
| Groq | `GROQ_API_KEY` | `pip install langchain-groq` | https://console.groq.com/keys |
| OpenRouter (free models) | `OPENROUTER_API_KEY` | `pip install langchain-openai` | https://openrouter.ai/keys |

```bash
export GROQ_API_KEY="your-key-here"
python -m docqa_agent ask "What is the fine for a late book?"
```

If several keys are set, Gemini wins first, then Groq, then OpenRouter.
Set `DOCQA_MODEL` to override the default model name for the chosen provider.
Provider packages are imported lazily, so the core install works without any
of them; setting a key without its package gives a clear install message.

## Tests

```bash
pip install pytest
python -m pytest
```

The suite covers chunking and overlap, BM25 ranking and grading, citations,
the not-in-documents fallback, graph routing, thread memory and follow-ups,
the tools (including calculator safety), provider selection without keys,
the mock model, and the command-line interface. All tests run offline with
the mock model.

## Honest limits

- Retrieval is BM25 over words, not embeddings over meaning. A question
  phrased with completely different vocabulary than the document may retrieve
  nothing, and the agent will say so rather than guess.
- Only plain-text formats (`.md`, `.txt`) are loaded. There is no PDF or
  Word parsing and no OCR.
- Conversation memory is in-process (`MemorySaver`); it does not survive a
  restart and is not shared between processes.
- The mock model is extractive, not generative. Real answer quality,
  phrasing and reasoning depend on the live model you configure, which has
  not been tested here because no free key was available in the build
  environment.
- Free-tier model names and availability change over time; use `DOCQA_MODEL`
  if a default name is retired by a provider.

## Project layout

```
docqa_agent/
  documents.py    loading documents, overlapping chunking, the store
  retrieval.py    BM25 index and relevance grading (standard library only)
  graph.py        the LangGraph StateGraph and DocQAAgent
  tools.py        search, list, stats and calculator tools
  config.py       provider selection from environment variables
  mock_model.py   deterministic extractive mock chat model
  prompts.py      answering prompt and citation format
  cli.py          ask / list / stats / demo / chat commands
  sample_documents/  seeded generic documents
tests/            pytest suite
examples/         example questions to try
```

See [docs/architecture.md](docs/architecture.md) for the design choices,
[examples/questions.txt](examples/questions.txt) for questions to try, and
[examples/ask_your_own.py](examples/ask_your_own.py) for using your own
documents from Python.

## License

MIT. See [LICENSE](LICENSE).
