# Workspace instructions

Do not maintain backward compatibility in this workspace. When changing a format, API, configuration, or workflow, update its in-repository callers, tests, and documentation to use the new version directly. Do not add or retain legacy fallbacks, compatibility shims, or dual-format support.

The model must answer user questions. Do not add hardcoded answers, prompt-specific shortcuts, or fallback answers in the CLI. The CLI may validate model output and execute permitted tool calls requested by the model.

When addressing overfitting or poor generalization, prioritize the graph-based LLM architecture and design training data alongside it. Investigate how graph construction, node and edge representations, and message passing affect the observed failures. Use training and held-out examples that test the intended architectural improvement. Treat checkpoint selection and early stopping as supporting controls.

Ensure the training corpus includes the factual knowledge queried by the scorer, especially facts required by the expected answer that are not supplied in the question context. Train on those facts using independent questions and explanations, while keeping the scoring questions themselves held out. For reasoning and compositional tests, train the underlying operations and relationships while holding out specific instances and combinations.

The project explores whether a grammar-driven graph architecture can improve on Transformers. Use grammars to define structure and relationships for graph computation. Do not introduce query/key/value (Q/K/V) attention.

Normalize recognized contractions, informal surface forms, and synonyms with the CSV-backed prose patcher before parsing. Extend `grammars/prose_normalizations.csv` for lexical equivalence; reserve grammar productions for structural language relationships.

PyTorch is installed by `./install.sh` outside the uv lockfile (ROCm build by default, or the backend named by `ROCM_TORCH_BACKEND`). Never run bare `uv sync` or `uv run`: they reinstall the lockfile's PyPI wheel over the GPU build. Use `uv run --no-sync` or `.venv/bin/python` for commands, and re-run `./install.sh` after dependency changes.
