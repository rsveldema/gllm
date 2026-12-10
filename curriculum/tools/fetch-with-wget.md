# Fetch a page with wget

To inspect a public page without creating a local file, use wget with an output destination of `-`. Limit the request to one attempt.

```bash
wget --tries=1 --timeout=20 -O - https://example.com/
```

The HTML goes to standard output and progress messages go to standard error.
