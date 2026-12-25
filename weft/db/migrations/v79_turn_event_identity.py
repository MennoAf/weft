"""Turn event identity + source-session episode reconciliation (Wick connector).

Two identities the Wick turn-connector contract relies on:

* ``episode_turns.event_id`` — caller-supplied idempotency key for a turn.
  Unique per episode (partial index so legacy NULL rows never conflict),
  which makes ``weft_turn_append`` retries safe: the same event re-sent
  resolves to the original row instead of allocating a second turn.
* ``episodes.source_session_id`` — the provider-namespaced source session
  an episode was reconciled from. Unique per (user_id, project_id) so
  ``weft_episode_reconcile`` is create-or-get for a given source session.

Structural style mirrors v71_source_session_identity: plain nullable TEXT
columns, no CHECK constraint (the 500/512-char limits live at the Pydantic
model boundary), partial unique indexes so NULL rows are unconstrained.

Public Weft 1.0.0 skips v77–v88 and already records v89. The migration
runner checks each version against the ledger, so it applies missing v79
on upgrade without rerunning v89 or changing the schema head.
"""

from __future__ import annotations

VERSION = 79
DESCRIPTION = "turn event_id + episode source_session_id identity"
SQL = r"""
ALTER TABLE episode_turns
    ADD COLUMN IF NOT EXISTS event_id TEXT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_episode_turns_event_id
    ON episode_turns (episode_id, event_id)
    WHERE event_id IS NOT NULL;

ALTER TABLE episodes
    ADD COLUMN IF NOT EXISTS source_session_id TEXT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_episodes_source_session
    ON episodes (user_id, project_id, source_session_id)
    WHERE source_session_id IS NOT NULL;
"""

MIGRATION = (VERSION, DESCRIPTION, SQL)
