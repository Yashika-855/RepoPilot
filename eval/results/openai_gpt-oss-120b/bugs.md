Model: openai/gpt-oss-120b

Planted bugs found: 2/5
Other verified findings (check each for false alarms): 1

- src/itsdangerous/signer.py:175-180 The `secret_key` property assumes that `self.secret_keys` is non‑empty and accesses `self.secret_keys[-1]`. If the signer is instantiated with an empty iterable for `secret_key`, this will raise an IndexError at runtime.
