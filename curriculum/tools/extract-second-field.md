# Extract the second field from each line

To retrieve the second whitespace-separated field from each line of the arithmetic curriculum, request field two.

```text
<tool>{"name":"awk","arguments":{"path":"curriculum/math/arithmetic.txt","field":2}}</tool>
```

Field numbers start at one.
