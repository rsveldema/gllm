# Summarize unstaged edits

When asked which files have unstaged edits and how large those edits are, request a diff summary.

```text
<tool>{"name":"git","arguments":{"args":["diff","--stat"]}}</tool>
```

The summary reports changed files and line counts.
