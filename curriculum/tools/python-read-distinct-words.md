# Extract distinct words from a file

Read a text file and print each alphabetic word once. Fold case before checking whether a word has already appeared.

```python
with open("README.md", encoding="utf-8") as source:
    text = source.read()

words = "".join(char if char.isalpha() else " " for char in text).split()
seen = set()
for word in words:
    key = word.casefold()
    if key not in seen:
        seen.add(key)
        print(word)
```

The output preserves first appearance and original spelling. Punctuation acts as a separator.
