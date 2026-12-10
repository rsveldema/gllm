# Identify the active branch

A user wants the name of the branch currently checked out.

```text
<tool>{"name":"git","arguments":{"args":["branch","--show-current"]}}</tool>
```

An empty result can mean that HEAD is detached.
