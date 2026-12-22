# warrant-core

Checks a [Sevenbox](https://github.com/sevenboxlabs/sevenbox) store and
tells you which records were changed after they were written. It is a small
Apache 2.0 package with no dependencies.

Sevenbox records each decision of an AI agent as a Warrant. The id of a
Warrant is a hash of its content, its parents, its kind and its schema
version, so a record that was edited no longer matches its own id. With
this package someone who receives a `sevenbox.db` file, such as an auditor,
can check that without installing Sevenbox.

```bash
pip install warrant-core==0.0.1
python -m warrant_core sevenbox.db
```

```
sevenbox.db: 6 records, 0 problems
```

When something is wrong it prints one line per problem and exits with 1.
The file is opened read only.

From Python:

```python
from warrant_core import compute_id, verify_store

for problem in verify_store("sevenbox.db"):
    print(problem.record_id, problem.reason)

compute_id({"order_id": "4471"}, [], "axiom", "1.0")
```

## What it checks

- The id of each record matches its content, parents, kind and schema version.
- Every parent and every superseded record is in the file.
- Only an axiom has no parents.

## What it does not check

- The captured request and response, the confidence label, the
  reversibility and the origin are not part of the id, so a change to them
  is not detected.
- Someone who edits a record can also recompute its id and the ids of
  everything that depends on it. To detect that, keep the ids somewhere
  else and compare them.
- Records that were deleted, unless another record points to them.

## This is not the Sevenbox engine

The engine is also called `warrant-core`, from version 0.1.0 on. It is
compiled, has its own evaluation terms, and is distributed from the GitHub
releases of Sevenbox, not from PyPI. To use Sevenbox, follow the
[install steps](https://github.com/sevenboxlabs/sevenbox#install). The
engine replaces this package when you install it.
