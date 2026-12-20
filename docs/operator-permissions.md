# Operator permissions

Who can do what on the Weft MCP server, and where that is enforced.

Weft has two caller modes, bound to the bearer token at issuance time
(`weft_tokens.caller_mode`, enum-checked at the database layer):

- **supervisor** — the operator: the human, or a trusted process holding an
  operator credential. Full write authority.
- **agent** — an autonomous agent running against Weft (for example inside
  an agent container). Untrusted write authority: it can read everything
  scoped to its user and manage memory-domain state, but it cannot change
  authorization or control state.

The middleware resolves the caller mode from the token row on every
`/mcp` request (`weft/mcp/server.py`, `UserIdentityMiddleware`). The
`X-Weft-Caller-Mode` header can only *downgrade* a supervisor credential
to agent for local testing; an agent credential always resolves to
`agent` regardless of headers. The caller mode reaches tool handlers via
the `weft.auth.current_caller_mode` contextvar.

## Enforcement model

Authorization is enforced **in the tool handler body, before the first
side effect** — not at the MCP boundary. A handler that lacks authority
returns a structured error dict (`{"error": ..., "tool": ...}`) and makes
no database write. This is deliberate: it works identically for stdio,
HTTP, and API-key clients, and it keeps the gate auditable by grepping
handler bodies.

Three gate helpers live in `weft/mcp/tools.py`:

| Gate | Covers |
| --- | --- |
| `_supervisor_gate` | `weft_token_issue` / `weft_token_list` / `weft_token_revoke` (credential management) |
| inline check in `weft_quarantine_review` | `approve` / `reject` / `merge` actions (`list` stays open — read-only) |
| `_operator_gate` + `is_operator_only_tool` | the 13 operator-only tools listed below, including delegation through `weft_board_act` |

Telemetry narrowing (not a refusal): `weft_check_health` returns
deployment-level tool-usage detail only to supervisors; agent callers get
a coverage status without the detail.

## Operator-only tools

Agent-mode callers are refused for these 13 tools. Each refusal is logged
as a warning and returns `{"error": "...operator-only...", "tool": ...}`.

### Autonomy and calibration — the agent must not govern itself

| Tool | Why operator-only |
| --- | --- |
| `weft_autonomy_set` | Creates or rewrites an action policy tier (`never`/`earned`/`always`) — the tiers that decide what the agent is allowed to do. |
| `weft_autonomy_calibrate` | Promotes/demotes a policy tier directly. |
| `weft_calibrate` | Records a calibration event; calibration history drives automatic tier changes. A fabricated "approved" event could promote the agent's own tier. |

### Degradation policies — the health safety net

| Tool | Why operator-only |
| --- | --- |
| `weft_degradation_set` | Creates policies that pause, restart, or restrict the system on health triggers. The watched code must not be able to rewrite the rules that watch it. |

Reads stay open: `weft_degradation_check` and `weft_degradation_list`.

### Alerts — the operator notification channel

| Tool | Why operator-only |
| --- | --- |
| `weft_alert_create` | Alerts page or notify the operator; an agent must not be able to fabricate them (notification spam, false urgency, social engineering). |
| `weft_alert_dismiss` | Dismissal prevents an alert from firing — an agent hiding evidence of a problem defeats the alert's purpose. |
| `weft_alert_suppress` | Mutes an `(alert_type, dedup_key)` pair for hours. |
| `weft_alert_unsuppress` | Lifts a suppression (symmetry with suppress). |

Reads stay open: `weft_alert_list`.

### Trigger lifecycle — operator-configured automation

| Tool | Why operator-only |
| --- | --- |
| `weft_trigger_delete` | Permanently removes a proactive trigger, silently killing configured automation. |
| `weft_trigger_fire` | Inflates `fire_count`; reaching `max_fires` retires a trigger (status `fired`). Burning out a trigger is the same effect as deleting it, just quieter. The scheduler records real fires through the store layer, not this MCP tool, so gating the tool does not affect internal automation. |

`weft_trigger_create` stays agent-allowed: it *adds* automation and does
not remove or corrupt existing triggers. Reads stay open:
`weft_trigger_list`, `weft_trigger_due`.

### Workspaces — shared-brain access control

| Tool | Why operator-only |
| --- | --- |
| `weft_workspace_create` | Creates a shared memory scope — part of the access-control surface. |
| `weft_workspace_add_member` | Grants another identity read access to every memory in a shared brain. |
| `weft_workspace_remove_member` | Revokes that access. |

`weft_workspace_list` stays open (read-only; only returns the caller's own
memberships).

## Delegation surfaces

`weft_board_act` fires an allowlisted write tool through
`weft.board.ACT_ALLOWLIST` (tracker close/snooze/dismiss/update, alert
dismiss, trigger delete/fire). Because it dispatches store-layer
functions directly — not through the MCP handlers — it applies
`is_operator_only_tool` to the delegated tool name and refuses
agent-mode callers for `weft_alert_dismiss`, `weft_trigger_delete`, and
`weft_trigger_fire`, with the refused tool named in
`delegated_tool`. Tracker triage remains fully agent-allowed.

## What agents keep

The agent toolset is unchanged: recall/remember/revise/forget, prime and
focus, board, trackers and lists, episodes, entities, behaviors, modes,
check-ins, handoff, ingest, and the read side of alerts/autonomy/
degradation/triggers. Board triage of trackers through `weft_board_act`
is preserved.

## Known residual paths (accepted, documented)

- `weft_ingest` can create alerts as a side effect of intent extraction.
  The mapping is fixed (`reminder`/`action_item`/`follow_up` intents →
  `follow_up`/`due_task` alert types with a date parsed from the text); it
  cannot mint arbitrary alert types or Slack-channel alerts. This is the
  intended personal-assistant flow, not an authorization bypass.
- The localhost board overlay (`POST /act` in `weft/board_server.py`)
  dispatches the same `ACT_ALLOWLIST` over HTTP without the MCP
  caller-mode contextvar. It is an operator-facing local surface; if it
  is ever exposed beyond localhost, it needs its own gate.

## Testing

`tests/test_operator_only_tools.py` is the dedicated regression suite:
it asserts every operator-only tool refuses agent-mode callers before any
side effect, that supervisors still reach the store layer for each one,
that `weft_board_act` cannot be used to delegate an operator-only write
in agent mode, and that the gate set matches the documented surface
exactly (so a new tool cannot silently join or leave the set).
