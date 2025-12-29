# Repository Guidelines

## Project Structure

- `app/`: application source code (API → Service → Repository → Model), plus shared utilities.
- `app/db/`: SQLAlchemy models and Unit of Work (UoW) implementation.
- `app/constants/`: shared constants (prefer these over ad-hoc literals).
- `app/lib/blockchain/`: wrappers around chain SDKs/clients (service layer must not call chain libraries directly).
- `docs/`: deeper technical documentation and design notes.
- `entrypoint/`: runnable entrypoints (e.g., initialization jobs).
- Tests live next to the code they cover, e.g. `app/service/<area>/test/test_<module>.py`.

## Build, Test, and Development Commands

- Create venv: `python -m venv venv && source venv/bin/activate`
- Run initialization: `python entrypoint/run_initialization.py --chain ethereum --protocol wallet`
- DB migration (preferred workflow):
  - Generate: `python manage.py db makemigration -m "describe_change"`
  - Apply: `python manage.py db migrate`
  - Avoid editing `alembic/versions/` by hand unless explicitly necessary.

## Coding Style & Naming

- Python 3.11, PEP 8, 4-space indentation, keep lines reasonably short.
- Imports: standard library → third-party → local; avoid unused imports.
- No implicit “fallbacks” when upstream data contracts are fixed; normalize minimally at the boundary and keep the shape consistent end-to-end.
- ORM models: access fields directly (`obj.field`), do not use `getattr` for known attributes; handle nullable fields via business semantics (e.g., `int(obj.balance_raw or 0)`).

## Testing Guidelines

- Use `pytest` with explicit test environment overrides; never run tests against dev/prod resources.
- Recommended:
  `ENV=test DATABASE_URL=postgresql+asyncpg://postgres:root123@localhost:5432/btcfi-service-test REPLICA_DATABASE_URL=postgresql+asyncpg://postgres:root123@localhost:5432/btcfi-service-test REDIS_URL=redis://:@localhost:6379/1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q -p pytest_asyncio.plugin -p pytest_timeout --timeout=120 --timeout-method=thread --maxfail=1`

## PR & Change Hygiene

- Keep changes scoped to the request; avoid “drive-by” refactors.
- Do not delete files without explicit confirmation.
- If commit history conventions are unclear, prefer Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`) and include a clear PR description with context and verification steps.
