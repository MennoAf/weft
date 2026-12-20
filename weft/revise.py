"""Version-aware memory updates — create new versions, archive old ones.

Revision workflow:
1. Lock the active memory row (``SELECT ... FOR UPDATE``) inside the write
   transaction. A second revision racing on the same row blocks here and then
   re-evaluates the ``status = 'active'`` predicate, so concurrent revisions
   serialize instead of forking two active superseding versions.
2. Create a new memory with updated content + new embedding, stamped with the
   same write-path contract as ``store_memory``: the current
   ``embed_composition_version`` (so the stored vector always matches
   ``embed_text_for_memory(content, topic)``), caller-mode
   ``write_provenance``, and the Layer-3 instruction-shape quarantine for
   agent-provenance content.
3. Add a 'supersedes' relationship (new → old).
4. Archive the old memory — unless the new version was quarantined
   (``review_status='pending_review'``). Pending content must never displace
   the retrievable active predecessor; :func:`weft.quarantine.approve_pending`
   archives the predecessor when the supervisor later promotes the successor.
5. Keep quarantined content quarantined across revisions: revising a
   ``pending_review`` memory as an agent caller yields another
   ``pending_review`` successor, so unreviewed content can never activate
   itself by replacing its own quarantined version.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import asyncpg

from weft.auth import current_user_id, get_caller_mode
from weft.db.connection import acquire
from weft.models import (
    Memory,
    MemoryStatus,
    PreferenceMetadata,
    MemoryType,
    RelationType,
    _weft_id,
)
from weft.quarantine import looks_like_instruction
from weft.store import EMBED_COMPOSITION_VERSION, _row_to_memory
from weft.tokens import estimate_tokens

logger = logging.getLogger(__name__)

_UNSET = object()


class RevisionTopicChanged(ValueError):
    """The inherited tags changed while the embedding was being computed."""


async def revise_memory(
    pool: asyncpg.Pool,
    memory_id: str,
    new_content: str,
    *,
    embedding: list[float] | None = None,
    new_confidence: float | None = None,
    new_topic: list[str] | None = None,
    expected_topic: list[str] | None = None,
    new_type: MemoryType | None = None,
    new_project_id: str | None = _UNSET,
    new_pinned: bool | None = _UNSET,
    review_after: datetime | None = _UNSET,
    preference_metadata: object = _UNSET,
) -> tuple[Memory, Memory]:
    """Create a new version of a memory, superseding the old one.

    Returns (new_memory, predecessor_memory). The predecessor is archived
    unless the new version was quarantined (``new_memory.review_status ==
    'pending_review'``), in which case it stays active. Revising a
    quarantined (``pending_review``) memory as an agent caller quarantines
    the successor too — pending content cannot promote itself to active.

    Raises ValueError if the memory is not found, or if it is no longer the
    active version (a concurrent revision superseded it — retry against the
    current active memory).
    """
    new_id = _weft_id()
    now = datetime.now(timezone.utc)
    token_count = estimate_tokens(new_content)
    async with acquire(pool) as conn:
        async with conn.transaction():
            # Lock the current active version. Under READ COMMITTED, if another
            # revision already superseded this row, the lock wait ends with the
            # predicate re-checked against the updated row and yields no row —
            # the guard below turns that race into a clear error instead of a
            # second active successor.
            row = await conn.fetchrow(
                "SELECT * FROM memories WHERE id = $1 AND status = 'active' FOR UPDATE",
                memory_id,
            )
            if row is None:
                current_status = await conn.fetchval(
                    "SELECT status FROM memories WHERE id = $1", memory_id
                )
                if current_status is None:
                    raise ValueError(f"Memory {memory_id} not found")
                if current_status == "active":
                    raise ValueError(f"Memory {memory_id} is not writable by this caller")
                raise ValueError(
                    f"Memory {memory_id} is no longer active (status={current_status}); "
                    "revise its current version instead"
                )
            old = _row_to_memory(row)
            if expected_topic is not None and (old.topic or []) != expected_topic:
                raise RevisionTopicChanged("Memory topics changed during revision; retry the edit")

            resolved_review = old.review_after if review_after is _UNSET else review_after
            resolved_type = new_type if new_type is not None else old.type
            resolved_topic = new_topic if new_topic is not None else old.topic
            resolved_confidence = new_confidence if new_confidence is not None else old.confidence
            resolved_project_id = old.project_id if new_project_id is _UNSET else new_project_id
            resolved_pinned = old.pinned if new_pinned is _UNSET else bool(new_pinned)
            if preference_metadata is _UNSET:
                resolved_preference_metadata = old.preference_metadata
            elif preference_metadata is None:
                resolved_preference_metadata = None
            else:
                resolved_preference_metadata = PreferenceMetadata.model_validate(preference_metadata)
            if resolved_type is not MemoryType.preference and resolved_preference_metadata is not None:
                raise ValueError(
                    "retyping away from preference requires explicit preference_metadata=null"
                )

            # Write-path parity with store_memory: the new version's provenance
            # comes from the writing caller, and agent-provenance content that
            # reads as an instruction lands in quarantine.
            write_provenance = get_caller_mode()
            review_status = "active"
            if write_provenance == "agent" and looks_like_instruction(new_content):
                review_status = "pending_review"
                logger.info(
                    "revise_memory: quarantined revision as pending_review (id=%s)",
                    new_id,
                )
            if old.review_status == "pending_review" and write_provenance == "agent":
                # Pending correctness: quarantined content cannot be
                # laundered into an active version through revision. An
                # agent whose quarantined write is revised must not flip
                # the chain to active just because the replacement text
                # slips past the instruction-shape heuristic — the
                # successor stays pending so the supervisor's approve /
                # reject / merge decision still governs. (A supervisor
                # revising pending content is itself the review decision,
                # so its revision activates normally below.)
                review_status = "pending_review"
                logger.info(
                    "revise_memory: pending predecessor keeps successor in "
                    "quarantine (id=%s)",
                    new_id,
                )

            # 1. Insert new memory
            await conn.execute(
                """
                INSERT INTO memories (
                    id, type, topic, content, source, confidence,
                    token_count, created_at, updated_at, accessed_at,
                    access_count, project_id, agent_id, embedding, status, pinned,
                    review_after, user_id, preference_metadata, workspace_id,
                    project_facets, write_provenance, review_status, embed_composition_version
                ) VALUES (
                    $1, $2, $3, $4, $5, $6,
                    $7, $8, $8, $8,
                    0, $9, $10, $11::vector, 'active', $13,
                    $12, nullif(current_setting('app.user_id', true), ''), $14::jsonb,
                    $15, $16, $17, $18, $19
                )
                """,
                new_id,
                resolved_type.value,
                resolved_topic,
                new_content,
                old.source.value,
                resolved_confidence,
                token_count,
                now,
                resolved_project_id,
                old.agent_id,
                embedding,
                resolved_review,
                resolved_pinned,
                resolved_preference_metadata.model_dump_json()
                if resolved_preference_metadata is not None else None,
                old.workspace_id,
                old.project_facets,
                write_provenance,
                review_status,
                EMBED_COMPOSITION_VERSION,
            )

            # 2. Link: new supersedes old
            await conn.execute(
                """
                INSERT INTO memory_relationships (source_id, target_id, relation, created_at, user_id)
                VALUES ($1, $2, $3, $4, nullif(current_setting('app.user_id', true), ''))
                ON CONFLICT (source_id, target_id, relation) DO NOTHING
                """,
                new_id,
                old.id,
                RelationType.supersedes.value,
                now,
            )

            if review_status == "pending_review":
                # Quarantine: pending content must never displace the active
                # predecessor. The predecessor stays retrievable until the
                # supervisor approves the successor (approve_pending archives
                # it then) or rejects it (hard-delete, predecessor untouched).
                pass
            else:
                # 3. Archive the old memory. review_status is resolved
                # alongside so a predecessor that was itself pending_review
                # (resolved by a supervisor's revision) leaves the review
                # queue instead of sitting there as an unapprovable
                # archived row.
                await conn.execute(
                    "UPDATE memories SET status = 'archived', review_status = 'active', "
                    "updated_at = now() "
                    "WHERE id = $1 AND status = 'active'",
                    old.id,
                )

        # Post-commit hygiene hooks — best-effort, never abort the revision
        # (same non-raising contract as store_memory's invalidation hook).
        # They run inside the acquire() context so app.user_id is still set
        # for the RLS-scoped UPDATEs.
        if resolved_topic:
            try:
                from weft.topic_digest_cache import mark_stale_for_tags
                user_id_val = current_user_id.get()
                if user_id_val:
                    # Both the inherited and the new tags can be affected: the
                    # memory's contribution under the old tags changed (its
                    # active version was replaced) and the new tags gained one.
                    tags = list(dict.fromkeys([*(old.topic or []), *resolved_topic]))
                    await mark_stale_for_tags(pool, user_id_val, tags)
            except Exception as exc:
                logger.warning(
                    "revise_memory: digest invalidation failed (id=%s): %s",
                    new_id,
                    exc,
                )
        if review_status != "pending_review":
            # The predecessor was archived above — follow its canary probes to
            # the successor so the audit keeps probing the live version instead
            # of disabling them as orphans. On the quarantined path the
            # predecessor stays active and keeps its probes; approve_pending
            # repoints them when it archives the predecessor.
            try:
                from weft.canary import repoint_probes_after_supersede
                await repoint_probes_after_supersede(pool, old.id, new_id, new_content)
            except Exception as exc:
                logger.warning(
                    "revise_memory: canary probe repoint failed (id=%s): %s",
                    new_id,
                    exc,
                )

    new = Memory(
        id=new_id,
        type=resolved_type,
        topic=resolved_topic,
        content=new_content,
        source=old.source,
        confidence=resolved_confidence,
        token_count=token_count,
        created_at=now,
        updated_at=now,
        accessed_at=now,
        access_count=0,
        project_id=resolved_project_id,
        agent_id=old.agent_id,
        status=MemoryStatus.active,
        pinned=resolved_pinned,
        review_after=resolved_review,
        preference_metadata=resolved_preference_metadata,
        workspace_id=old.workspace_id,
        project_facets=old.project_facets,
        write_provenance=write_provenance,
        review_status=review_status,
    )

    if review_status == "pending_review":
        # Quarantined path: the predecessor row is untouched in the DB.
        predecessor = old
    else:
        predecessor = Memory(
            **{**old.model_dump(), "status": MemoryStatus.archived, "updated_at": now},
        )
    return new, predecessor
