# Features

Each statement can be checked by a test or by using the app.

## Ingestion

- Accepts pasted text and .txt, .md and .pdf files up to 2 MB. Other types are refused with a clear message.
- Splits text at sentence boundaries into chunks of about 110 words.
- Replaces pronouns with the name they stand for before looking for facts. Claude does this when it is
  configured; a rule does it otherwise. The original text is what users see.
- Finds entities with spaCy and joins short forms to the full name in the same document ("Rao" to "Meera Rao").
- Extracts facts as (entity, relation, entity), each linked to the chunk that states it.
- If the graph write fails, the PostgreSQL write is undone.
- Removing a document removes its chunks, its facts, and entities nothing else mentions.

## Question answering

- The planner splits the question into searches and finds its named entities in the graph.
- Vector searches and Cypher queries run in parallel.
- Results are merged, re-ranked by a cross-encoder, then expanded one hop through shared entities.
- Two-chunk paths are scored as pairs, so a second document that shares no words with the question can be found.
- In comparison questions, every compared entity gets a place in the results.
- Answers cite numbered sources and say so when the sources do not contain the answer.
- Without an LLM, the answer is the closest sentences from the documents, labelled as such.

## Demo UI

- Shows GraphRAG and standard RAG answers to the same question side by side.
- Marks each source as found by vector search, the graph or both, and names the entity that linked it.
- Lists every planned step with its result count and time.
- Draws the facts behind the answer. Selecting an entity highlights its facts; the same facts are available as a list.
- Shows the last saved benchmark, or nothing if there is none.
- Works with a keyboard, on a phone, and in light and dark mode.

## Not included

- Login, user accounts and per-user documents
- Merging of different spellings of a name across documents
- Scanned PDFs, which would need text recognition
