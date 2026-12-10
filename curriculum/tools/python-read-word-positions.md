# Extract words by position

Read a UTF-8 text file and split it on whitespace. The first, third, and last words have indices zero, two, and minus one.

```python
with open("README.md", encoding="utf-8") as source:
    words = source.read().split()

for label, index in (("first", 0), ("third", 2), ("last", -1)):
    if -len(words) <= index < len(words):
        print(label, words[index])
```

The bounds check handles empty files and files with fewer than three words. Whitespace splitting preserves attached punctuation.
