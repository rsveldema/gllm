# Find a test class declaration

Search the training test file for class definitions that start at the beginning of a line.

```text
<tool>{"name":"grep","arguments":{"path":"tests/test_train.py","pattern":"^class "}}</tool>
```

Use the match to name the test class.
