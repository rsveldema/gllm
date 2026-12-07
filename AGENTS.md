# Workspace instructions

Do not maintain backward compatibility in this workspace. When changing a format, API, configuration, or workflow, update its in-repository callers, tests, and documentation to use the new version directly. Do not add or retain legacy fallbacks, compatibility shims, or dual-format support.

The model must answer user questions. Do not add hardcoded answers, prompt-specific shortcuts, or fallback answers in the CLI. The CLI may validate model output and execute permitted tool calls requested by the model.
