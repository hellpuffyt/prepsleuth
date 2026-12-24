# Contributing

A useful bug report has the output of `prepsleuth --json`, the lines of code that made the tensor, and the
versions of the libraries that ran them.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
ruff check . && ruff format --check .
mypy
pytest
```

- `tests/test_torch.py` runs only if PyTorch is installed. Run it after a change in `recipes.py`.
- A new recipe needs a test whose tensor comes from the library that it imitates, not from `recipes.py`.
- It does not guess. If several recipes fit, all are listed. If none fits, none is named.
- A new step multiplies the number of recipes. Say in the pull request how the time of one search changes.
