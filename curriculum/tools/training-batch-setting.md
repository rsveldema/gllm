# Locate a training setting

Search the default training configuration for the batch size key.

```text
<tool>{"name":"grep","arguments":{"path":"configs/train-config.json","pattern":"\"batch_size\""}}</tool>
```

Read the value from the matching line.
