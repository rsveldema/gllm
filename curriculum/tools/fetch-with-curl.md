# Fetch a page with curl

To print the HTML of a public page, pass its URL to curl. This example fails on HTTP errors, follows redirects, and gives the transfer a 20 second deadline.

```bash
curl --fail --silent --show-error --location --max-time 20 https://example.com/
```

The response body goes to standard output. Use the curl exit status to distinguish a failed request from a successful fetch.
