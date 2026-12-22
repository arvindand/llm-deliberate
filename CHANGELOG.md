# Changelog

## 0.1.2 - 2026-12-22

The launcher now uses `127.0.0.1` for both the API and the UI. Open `http://127.0.0.1:5173` after running `./start.sh`.

CSV and JSON downloads now support experiment names with accents, non-Latin characters and punctuation.

If OpenRouter is unavailable, the app uses the last model list it fetched during this session. With no cached list, you can still enter responses and rankings manually. Saved experiments stay as they are.

## 0.1.1 - 2026-12-12

When OpenRouter’s model list is unavailable, the fallback list now includes GPT-5.1, Claude Sonnet 4.5 and Claude Opus 4.5 alongside GPT-4o. The UI uses the same choices. Existing experiment records stay as they are.

Updated aiohttp, certifi, opentelemetry-api and Vite.

## 0.1.0 - 2026-10-31

First tagged research release, including the existing deliberation, voting and cost-analysis workflows.

- Add CI for the locked Python/backend tests, CLI/package build and frontend tests/build.
- Restore JSON experiment exports with `deliberate import path.json`, preserving response IDs, rounds, rankings and metadata. Existing experiments are never overwritten.
- Test the bundled no-key demo and export/import round trip, including rejected imports.
- Repair the bundled demo's stale round-zero markers to match its recorded responses and the current data model.
