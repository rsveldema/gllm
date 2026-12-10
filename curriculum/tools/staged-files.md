# Check the staging area

Before describing a pending commit, list the paths with staged changes.

```text
<tool>{"name":"git","arguments":{"args":["diff","--cached","--name-only"]}}</tool>
```

Use the returned paths to describe what is staged.
