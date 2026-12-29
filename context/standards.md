# Project standards

## Code

- Python 3.13 with type hints on every function signature. Plain functions first; a class only when it holds state.
- One responsibility per module. HTTP lives in `app/main.py`, database access in `app/stores`, and
  nothing in `app/retrieval` or `app/ingestion` imports FastAPI.
- Settings come from `app/config.py`. No `os.environ` calls or magic numbers elsewhere.
- Comments say why, not what. No commented-out code.
- No new dependency when the standard library or an installed package does the job.
- The UI is plain HTML, CSS and JavaScript with no build step and no scripts from other sites.

## Security

- Parameters for every SQL value and Cypher value. Only constants from the code may be formatted into a query.
- Document text can contain instructions aimed at the LLM. Keep it inside its tag in the prompt, and
  check what comes back: co-reference names must exist in the document, relations must join known
  entities, citations must point at supplied passages.
- Use `textContent`, never `innerHTML`, for anything that came from the server.
- Secrets only in `.env`, which is ignored by Git. Never log keys or whole documents.
- Uploads: limit the size, allow listed file types only, never write them to disk.
- The API has no login. Compose binds every port to 127.0.0.1; keep it so until there is one.

## Errors

- Catch the narrowest exception that can be handled. Otherwise let it reach the caller.
- API errors say what went wrong and what to do, in one sentence, without a stack trace.
- When the LLM fails, use the offline path and show the reason in the UI. Never hide it.

## Tests

- New behaviour needs a test that fails without it.
- Fast tests use no network and no databases. The rest are marked `integration`.
- Integration tests use their own corpus name and remove it afterwards.
- Test behaviour, not private details, so that refactoring does not break tests.

## Git

- Small commits with an imperative subject line, such as "Reserve a slot for each compared entity".
- Tests pass before every commit. Never commit `.env`, model files or downloaded datasets.
