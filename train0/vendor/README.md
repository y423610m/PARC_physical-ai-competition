# Vendored lerobot 0.6.0 (modified)

Source: https://github.com/huggingface/lerobot, version 0.6.0 (PyPI wheel `lerobot-0.6.0-py3-none-any.whl`).
License: Apache License 2.0 — see `lerobot/LICENSE`. Upstream attribution: see the repository-root `NOTICE`.

## Why this is vendored

The competition grading environment installs submission dependencies with **Python 3.10**
(`sys.executable` of the graders eval venv), but `lerobot==0.6.0` declares
`requires-python >= 3.12` on PyPI and therefore cannot be pip-installed there.
`policy_server.py` prepends this directory to `sys.path` so the patched copy is imported.

## Modifications (Apache-2.0 section 4(b) change notice)

All changes are Python 3.10 compatibility fixes; no behaviour of the policy is altered.

1. **PEP 695 generics rewritten** to `typing.Generic` / `TypeVar` (3.12-only syntax):
   - `lerobot/processor/pipeline.py` — `class DataProcessorPipeline[TInput, TOutput]`
   - `lerobot/utils/io_utils.py` — `def deserialize_json_into_object[T: JsonLike]`
   - `lerobot/datasets/streaming_dataset.py` — `class Backtrackable[T]`
   - `lerobot/motors/motors_bus.py` — `type NameOrID = ...`, `type Value = ...`
2. **Python 3.11+ `typing` names imported from `typing_extensions`** (`Self`, `Unpack`, ...)
   in 8 files, including `lerobot/policies/pretrained.py` and
   `lerobot/policies/smolvla/modeling_smolvla.py`.
3. **Missing import fix** in `lerobot/datasets/streaming_dataset.py` (`TypeVar`).

The two vendored copies (`train0/`, `train1/`) are byte-identical; each workspace keeps
its own copy so that a submission archive built from either directory is self-contained.
