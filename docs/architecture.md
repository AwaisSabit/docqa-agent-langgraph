# Architecture notes

## Why a graph instead of one prompt

A single prompt that stuffs every document into the context works until the
documents grow, and it cannot show its working. Splitting the job into graph
nodes makes each decision inspectable: routing is a named node, retrieval
scores are stored in state, relevance grading is a separate step that can
send the run to an honest fallback, and memory is checkpointed state rather
than a string the caller must resend.

## State

`AgentState` is a plain typed dictionary so the checkpointer can store it
without custom serialisers. Retrieved chunks travel through state as small
dictionaries (citation, document, chunk index, text, score, coverage,
matched terms), and `history` keeps each turn's question, answer, citations
and route.

## Retrieval choice

BM25 over stemmed content words, with the document name counted as a signal.
It needs no key, no embedding model and no network, ranks exact terms
(numbers, names, codes) well, and its scores explain themselves. The known
weakness is vocabulary mismatch: a question using none of the document's
words retrieves nothing. The grading node turns that weakness into an honest
"not in the documents" instead of a guess. Swapping in embeddings later only
means replacing `BM25Index.search`; the graph does not change.

## Grading thresholds

A chunk must score at least 0.5, match at least a third of the distinct
question terms, and share at least two terms with the question. Those numbers
were set against the seeded documents: a question sharing one word with a
document ("Does the library sell train tickets?") falls back, while real
questions keep their chunk. They are constructor arguments on `DocQAAgent`,
so a different corpus can tune them.

## Memory and follow-ups

`MemorySaver` checkpoints state per `thread_id`. A follow-up is detected
conservatively — an opening linker ("What about...?", "And...?") or a short
pronoun question ("How long is it?") — and its search query is expanded with
the previous question. Long questions are never treated as follow-ups, so a
new topic on the same thread is not polluted by the old one.

## Model boundary

The graph only needs an object with `invoke(messages)`. The built-in mock
model satisfies that interface extractively; real providers are built in
`config.py` from environment variables with lazy imports, so no provider
package is required for the core install or the tests.
