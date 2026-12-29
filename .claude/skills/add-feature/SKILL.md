---
name: add-feature
description: Add or change a feature in this repository from spec to tested code. Use for any request that adds behaviour to the API, pipeline or UI.
---
1. Read `context/features.md` and `context/architecture.md`. Write the new behaviour into
   `context/features.md` first, as statements that can be checked.
2. Find the module that already owns that responsibility and extend it. Add a module only if none fits.
3. Implement it under `context/standards.md`. If it calls the LLM, write the offline path as well.
4. Test the rule in `tests/`, including one failure case. Mark tests that need databases with
   `@pytest.mark.integration`.
5. Run the tests. If `app/retrieval` or `app/ingestion` changed, use the `benchmark` skill on `dev`.
6. For UI changes, open the page and use the feature, at phone width too.
7. Update `context/architecture.md` if a component, table, node type or endpoint changed.
8. Ask the `code-reviewer` agent for a review and fix what it finds.
