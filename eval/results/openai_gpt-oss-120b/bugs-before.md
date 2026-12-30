Model: openai/gpt-oss-120b

Planted bugs found: 1/5
Other verified findings (check each for false alarms): 1

- src/itsdangerous/encoding.py:11-17 `want_bytes` accepts any type and returns it unchanged when it is not a `str`. This can lead to downstream functions receiving unexpected non‑bytes objects (e.g., `int`, `list`) and failing with obscure errors.
