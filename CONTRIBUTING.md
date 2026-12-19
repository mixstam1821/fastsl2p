# Contributing

```bash
cargo test --release
pip install maturin -r requirements-dev.txt && maturin develop && pytest
```

* The SL2P arithmetic must keep matching SL2P-PYTHON: `tests/reference.rs` and
  `tests/safe_reference.rs` compare every value and flag. If you change the engine, run them.
* New behaviour needs a test (Rust in `tests/` or a unit test, or a pytest case in `tests/test_python.py`).
* Reference data is made by the scripts in `tools/` (they need SL2P-PYTHON; see their docstrings).

When reporting a problem with a product, please include the output of `fastsl2p info PRODUCT`,
the command you ran, and (if possible) where the product can be downloaded.
