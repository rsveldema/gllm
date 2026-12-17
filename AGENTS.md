# Workspace instructions

Do not maintain backward compatibility in this workspace. When changing a format, API, configuration, or workflow, update its in-repository callers, tests, and documentation to use the new version directly. Do not add or retain legacy fallbacks, compatibility shims, or dual-format support.

The model must answer user questions. Do not add hardcoded answers, prompt-specific shortcuts, or fallback answers in the CLI. The CLI may validate model output and execute permitted tool calls requested by the model.

When addressing overfitting or poor generalization, prioritize the graph-based LLM architecture and design training data alongside it. Investigate how graph construction, node and edge representations, and message passing affect the observed failures. Use training and held-out examples that test the intended architectural improvement. Treat checkpoint selection and early stopping as supporting controls.

The project explores whether a grammar-driven graph architecture can improve on Transformers. Use grammars to define structure and relationships for graph computation. Do not introduce query/key/value (Q/K/V) attention.

Normalize recognized contractions, informal surface forms, and synonyms with the CSV-backed prose patcher before parsing. Extend `grammars/prose_normalizations.csv` for lexical equivalence; reserve grammar productions for structural language relationships.
