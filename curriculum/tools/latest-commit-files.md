# Inspect the latest commit

A user asks which paths the latest commit touched.

```text
<tool>{"name":"git","arguments":{"args":["show","--name-only","--oneline","HEAD"]}}</tool>
```

Separate the commit subject from the file names in the result.
