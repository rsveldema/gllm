# Summarize recent commits

To review the last three changes, request a compact commit list.

```text
<tool>{"name":"git","arguments":{"args":["log","-n","3","--oneline"]}}</tool>
```

Each line pairs an abbreviated commit hash with its subject.
