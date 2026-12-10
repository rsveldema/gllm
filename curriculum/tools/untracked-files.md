# List untracked files

To check for new files that are outside version control and are not ignored, request the untracked path list.

```text
<tool>{"name":"git","arguments":{"args":["ls-files","--others","--exclude-standard"]}}</tool>
```

An empty list means no paths match that request.
