# Extract the first field from each line

To get the first whitespace-separated field from each line of the logic source text, request field one.

```text
<tool>{"name":"awk","arguments":{"path":"curriculum/logic.txt","field":1}}</tool>
```

Blank output lines can correspond to input lines without a first field.
