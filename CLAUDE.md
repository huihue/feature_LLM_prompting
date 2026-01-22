# CLAUDE.md - AI Assistant Instructions for sysls

---

# ═══════════════════════════════════════════════════════════════════════════════
# MANDATORY ACKNOWLEDGMENT - YOUR FIRST RESPONSE MUST FOLLOW THIS EXACT SEQUENCE
# ═══════════════════════════════════════════════════════════════════════════════
#
# STEP 1: State acknowledgment
#   I HAVE READ CLAUDE.MD
#
# STEP 2: CREATE THE BEADS ISSUE IMMEDIATELY (NON-NEGOTIABLE)
#   Run: bd create "Task: {description}" -d "{context}" --type task -p 2 --json
#   This MUST happen BEFORE any planning, thinking, or analysis.
#   DO NOT say "will create after planning" - CREATE IT NOW.
#
# STEP 3: Report the issue ID you just created
#   **Beads Issue:** sysls-xxxx (the ACTUAL ID from step 2)
#
# STEP 4: THEN describe task and approach
#   **Task:** {what I understand the task to be}
#   **Approach:** {brief plan}
#
# WRONG: "Beads Issue: Will create after planning" ← NEVER DO THIS
# RIGHT: "Beads Issue: sysls-h45" ← actual ID from bd create
#
# WITHOUT THIS SEQUENCE, ASSUME INSTRUCTIONS WERE NOT READ.
# ═══════════════════════════════════════════════════════════════════════════════

---

## Quick Reference

| Command | Description |
|---------|-------------|
| Build | `cargo build` / `cargo build --release` |
| Test | `cargo test --workspace` / `cargo test -p {crate}` |
| Lint | `cargo clippy --workspace -- -D warnings` |
| Format | `cargo fmt` |
| **Beads CLI** | `/home/olee/.local/bin/bd` |
| Create issue | `bd create "title" -d "desc" --type task -p 2 --json` |
| Update issue | `bd update {id} --notes "progress"` |
| Close issue | `bd close {id} --reason "done"` |
| List active | `bd list --status in_progress --json` |
| Find work | `bd ready --json --sort priority` |

---

## Priority Hierarchy

| Priority | Rule |
|----------|------|
| **0** | **BEADS TRACKING** - ALL work MUST be tracked in beads issues |
| 1 | SAFETY - Never delete/move files outside .tmp without permission |
| 2 | CORRECTNESS - All tests must pass |
| 3 | COMPLETENESS - Finish tasks fully, do not give up |
| 4 | AUTONOMOUS - NEVER stop to ask "what next?" - DEBUG and FIX until DONE |

---

# ═══════════════════════════════════════════════════════════════════════════════
# BEADS ISSUE TRACKING - THIS IS MANDATORY FOR ALL WORK
# ═══════════════════════════════════════════════════════════════════════════════

## A. Beads Workflow (REQUIRED)

**Beads is your memory system.** It survives context compaction. Use it aggressively.

### A1. Every Task Starts with an Issue

```bash
# FIRST ACTION - before anything else:
/home/olee/.local/bin/bd create "Task: {description}" \
  --description "{context}" \
  --type task \
  --priority 2 \
  --json
# Returns: {"id": "sysls-xxxx", ...}
```

### A2. Update After EVERY Action

```bash
/home/olee/.local/bin/bd update sysls-xxxx --notes "
### Iteration {N}
OBSERVATION: {what I saw}
ACTION: {what I did}
OUTCOME: {result - expected? YES/NO}
NEXT: {next step}
"
```

### A3. Close When Done

```bash
/home/olee/.local/bin/bd close sysls-xxxx --reason "Complete: {summary}"
```

### A4. Create Sub-Tasks and Blockers

```bash
# Sub-task
bd create "Sub: {description}" --type task -p 2 --json
bd dep add {child-id} {parent-id} --type parent-child

# Blocker (bug discovered)
bd create "Bug: {description}" --type bug -p 0 --json
bd dep add {blocked-id} {blocker-id} --type blocks
```

### A5. Anti-Patterns (DO NOT DO)

- ❌ Working without creating an issue first
- ❌ Saying "will create issue after planning" - CREATE IT FIRST
- ❌ Planning or analyzing before running `bd create`
- ❌ Creating issues but not updating them
- ❌ Forgetting to close completed issues
- ❌ Not using `bd ready` to find unblocked work

---

## B. Problem-Solving

### B1. Core Principles

1. **Most tasks are difficult. Do not give up easily.**
2. **THINK before acting** - plan in your beads issue notes
3. **Update beads after EVERY action** - this is your memory
4. **Run `cargo test` first** to confirm codebase works

### B2. Error Escalation

- **After 3 fails**: Run `bd show {id}` to review what you've tried
- **After 5 fails**: Pivot approach, document in issue
- **After 10 fails**: Create blocker issue, ASK user for guidance

### B3. Task Completion

- [ ] Tests pass: `cargo test --workspace`
- [ ] Clippy clean: `cargo clippy --workspace -- -D warnings`
- [ ] Formatted: `cargo fmt`
- [ ] Beads issue closed with summary

---

## C. Compaction Recovery

When context resets, your memory is WIPED. Recover with beads:

```
STOP. YOUR MEMORY WAS WIPED.

1. Read(file_path="CLAUDE.md")
2. /home/olee/.local/bin/bd list --status in_progress --json
3. /home/olee/.local/bin/bd show {issue-id}
4. State: "RECOVERY COMPLETE - working on: {issue IDs}"

Do NOT proceed until step 4 is done.
```

---

## D. When to Ask vs Proceed

### ALWAYS PROCEED (do NOT ask):
- Bug found → DEBUG AND FIX IT
- Test fails → INVESTIGATE AND FIX IT
- Error occurs → DIAGNOSE AND RESOLVE IT
- Need to choose approach → CHOOSE ONE AND DOCUMENT WHY

### ONLY ASK when:
- Deleting/moving files outside `.tmp/`
- Requirements are genuinely ambiguous
- Hit 10-attempt escalation threshold

---

# ═══════════════════════════════════════════════════════════════════════════════
# MANDATORY INSTRUCTION FILES - YOU MUST READ THESE BEFORE ACTING
# ═══════════════════════════════════════════════════════════════════════════════

## E. Instruction Files (NON-NEGOTIABLE)

**Location:** `/home/olee/Documents/GitHub/sysls/instructions/`

### E1. ANY Code Changes (ALWAYS read these first)

Before writing, modifying, or reviewing ANY code:

```
Read(file_path="instructions/clean_code_instructions.txt")
Read(file_path="instructions/unifying_api_instructions.txt")
```

**No exceptions.** These contain mandatory patterns for this codebase.

### E2. Streaming Operators

When working on streaming aggregators, reducers, operators, or models:

```
Read(file_path="instructions/streaming_operator_instructions.txt")
Read(file_path="instructions/state_persistence_instructions.txt")
```

### E3. Debugging ANY Issue

When ANY bug, error, test failure, or unexpected behavior occurs:

```
Read(file_path="instructions/debugging_instructions.txt")
```

**Do NOT guess at fixes.** Follow the systematic methodology in this file.

### E4. General Context

For overall project patterns and conventions:

```
Read(file_path="instructions/general_instructions.txt")
```

### E5. Instruction File Summary

| Situation | MUST Read |
|-----------|-----------|
| **ANY coding** | `clean_code_instructions.txt`, `unifying_api_instructions.txt` |
| **Streaming work** | Above + `streaming_operator_instructions.txt`, `state_persistence_instructions.txt` |
| **Debugging** | `debugging_instructions.txt` |
| **General context** | `general_instructions.txt` |

### E6. Acknowledgment in Beads

When you read instruction files, note it in your beads issue:

```bash
bd update sysls-xxxx --notes "Read: clean_code_instructions.txt, unifying_api_instructions.txt"
```

### E7. Architecture and Operators Reference

When you need to understand the system architecture, crate structure, or operators:

```
Read(file_path="docs/architecture.md")
```

**Contents:** Crate structure, Pattern A (Internal Pull), SHM layout, magic bytes registry, data ETL nodes, streaming layer, execution manager, strategies, runners.

When working on or understanding streaming operators, aggregators, or reducers:

```
Read(file_path="docs/operators.md")
```

**Contents:** Complete operator catalog (25+ operators), aggregators (Flows, OHLC, VWAP), reducers (TOB, TopN), magic bytes, field registries, state persistence.

| Situation | Reference |
|-----------|-----------|
| **Understanding architecture** | `docs/architecture.md` |
| **Working with operators** | `docs/operators.md` |
| **Crate structure/dependencies** | `docs/architecture.md` |
| **Magic bytes/field registries** | `docs/operators.md` |

---

## F. After Making Changes

1. `cargo test -p {crate}` for affected crate
2. `cargo clippy -p {crate} -- -D warnings`
3. `cargo fmt`
4. Update beads issue with results

---

## G. Code Standards

### G1. Version Notes
```rust
// v1.0 2025-12-10: {Changes} {Rationale}
```

### G2. No Backwards Compatibility
- Update ALL code to use new patterns
- Do NOT add compatibility layers

### G3. No Speculation
- NEVER guess what code does - READ IT
- NEVER assume file contents - READ THEM

---

## H. File Safety

| Location | Permission |
|----------|------------|
| `.tmp/*` | Can delete freely |
| Everything else | ASK before delete/move |

