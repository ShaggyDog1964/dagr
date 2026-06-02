# DAGger Schema Evolution Policy

## Forward Compatibility

DAGger uses Pydantic v2's `model_config = {"extra": "ignore"}` on all
`IdentificationContract` subclasses and `IdentificationReport`. This means:

- Old ledger files can be loaded by newer DAGger versions (extra fields ignored)
- New fields added in v0.2.0 will be absent in v0.1.0 ledgers but won't crash

## Backward Compatibility

We follow semantic versioning:
- **Patch versions** (0.1.x): No schema changes. Bug fixes only.
- **Minor versions** (0.x.0): New optional fields may be added. Old ledgers load fine.
- **Major versions** (x.0.0): Breaking schema changes. Migration guide provided.

## The `schema_version` Field

`IdentificationReport.schema_version = "dagr/v1"` is the schema version string.
If we make breaking changes, we will:
1. Bump to `"dagr/v2"`
2. Provide a migration function: `dagr.migrate.v1_to_v2(ledger_path)`
3. Keep v1 support for one major version

## Content-Addressed Stability

`contract_id` is a SHA-256 hash of the contract's canonical JSON. Adding a
new OPTIONAL field with a default value changes the JSON and therefore the hash.
For this reason, new fields in `DiffInDiffContract` or `IVContract` must either:
- Be excluded from the hash via `exclude={"new_field"}` in `model_dump_json()`
- Or be accepted as a breaking change (bumps the minor version)

## The `extra = "ignore"` Strategy

All contract and result models use:
```python
model_config = {"frozen": True, "extra": "ignore"}
```

This lets DAGger read ledger files written by any version without crashing on
unknown fields. The tradeoff: silently dropped fields on round-trip. For this
reason, never rely on round-trip fidelity across major versions without migration.
