# Check the Python requirement

Look for the Python version declaration in the project metadata.

```text
<tool>{"name":"grep","arguments":{"path":"pyproject.toml","pattern":"^requires-python\\s*="}}</tool>
```

Report the version constraint as written.
