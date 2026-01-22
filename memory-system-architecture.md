# Memory & Instruction System Architecture for AI Agents

This document describes the durable memory system implemented in this repository for AI coding agents. It's designed to prevent AI sessions from "forgetting" context, lessons, and decisions across conversation resets and compaction.

---

## Overview: Three-Layer Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    CLAUDE.md (Entry Point)                      │
│  Master instructions, priority hierarchy, mandatory workflow    │
└──────────────────────────────┬──────────────────────────────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         ▼                     ▼                     ▼
┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
│     Beads       │   │   Memory Bank   │   │  Claude Rules   │
│   (.beads/)     │   │  (memory-bank/) │   │  (.claude/)     │
│                 │   │                 │   │                 │
│  Event log +    │   │  Curated fast-  │   │  Modular auto-  │
│  issue tracker  │   │  retrieval      │   │  loaded rules   │
│  (write-for-    │   │  context        │   │  (scoped by     │
│  retrieval)     │   │  (read-first)   │   │  file path)     │
└─────────────────┘   └─────────────────┘   └─────────────────┘
```

The system has three complementary components:

1. **Beads** — Detailed event log and issue tracker (write-for-retrieval)
2. **Memory Bank** — Curated, fast-retrieval project context (read-first)
3. **Claude Rules** — Modular, path-scoped behavior instructions (auto-loaded)

All three are git-tracked, making the AI's memory portable and version-controlled.

---

## 1. Beads (`.beads/`) — The Event Log

### What It Is

[Beads](https://github.com/steveyegge/beads) is an AI-native issue tracking system that lives directly in your repository. It stores tasks, bugs, lessons, and decisions in a git-friendly format.

### Key Files

| File | Purpose |
|------|---------|
| `issues.jsonl` | Human-readable, git-syncable issue store |
| `beads.db` | SQLite database for fast local queries |
| `config.yaml` | Repository-level configuration |

### Purpose

Beads is the **audit trail**. Every task, bug, lesson, decision, and incident is recorded here with structured notes. Unlike traditional issue trackers, it's designed for AI agents to read and write programmatically.

### CLI Commands

```bash
# Create an issue (MUST happen before any work begins)
bd create "Task: implement feature X" --type task -p 2 --json

# Update with progress notes
bd update sysls-xxxx --notes "
### Iteration 1
OBSERVATION: Found the bug in parser.rs
ACTION: Added bounds check
OUTCOME: Tests now pass
"

# Search for past learnings
bd search --label-any lesson,pitfall,incident "memory leak" --limit 10

# Close when done
bd close sysls-xxxx --reason "Complete: implemented feature X with tests"

# Find unblocked work
bd ready --json --sort priority
```

### Labels as Retrieval Channels

Labels make retrieval deterministic. When the AI encounters certain situations, it MUST file issues with specific labels:

| Label | When to Use |
|-------|-------------|
| `lesson` | Reusable takeaway from any fix or implementation |
| `pitfall` | Surprising gotcha that could trap future work |
| `incident` | User-visible breakage or data risk |
| `decision` | Design tradeoff with documented rationale |
| `perf` | Performance regression or optimization |
| `architecture` | Cross-cutting structural pattern |

### Causal Linking

All issues discovered during work MUST be linked back:

```bash
# Link discovered issue to parent task
bd create "Bug: null pointer in handler" \
  --type bug -p 0 \
  --deps discovered-from:sysls-xxxx \
  --json

# Mark blocker relationship
bd dep add sysls-xxxx sysls-yyyy --type blocks
```

---

## 2. Memory Bank (`memory-bank/`) — The Curated Brain

### What It Is

A set of Markdown files providing **fast-retrieval project context**. Unlike Beads (which is comprehensive and detailed), Memory Bank is **curated and kept accurate like code**.

### Core Files (Mandatory Read at Task Start)

| File | Purpose | Update Frequency |
|------|---------|------------------|
| `projectbrief.md` | Source of truth for scope and goals | Rarely |
| `productContext.md` | Why the project exists, UX goals | Occasionally |
| `systemPatterns.md` | Architecture, durable decisions, patterns | When patterns change |
| `techContext.md` | Tooling, setup, constraints, dependencies | When stack changes |
| `activeContext.md` | Current focus, recent changes, next steps | **Every task** |
| `progress.md` | What works, what's left, known issues | **Every task** |

### Long-Term Memory (`longTermMemory.md`)

An append-only log of noteworthy learnings that spans tasks and projects.

**Key characteristics:**
- **Append-only** — Never rewrite history; add corrections as new entries
- **Searchable** — Use `rg -n "{keywords}" memory-bank/longTermMemory.md`
- **Not fully read** — Skim relevant matches, don't read the whole file

**Required entry format:**
```
[DATETIME][FUNCTION][PROJECT][TASK]: [TYPE] - [INFO]
```

**Example entries:**
```
[2025-12-13T21:43:57+08:00][Infrastructure][SHMGraph][MagicBytesRegistrySync]: lessons - Fixed stale time-series magic bytes; keep magic registries + per-operator registry.rs in sync (Beads sysls-kbxu).

[2025-12-13T23:26:00+08:00][Infrastructure][AgentWorkflow][ExtensiveLoggingRule]: TASK_COMPLETED - Extensive logging rule created and integrated (Beads sysls-mshp closed).
```

### Retrieval Before Work

At the start of every task, the AI MUST:

```bash
# Read all core files
Read(file_path="memory-bank/projectbrief.md")
Read(file_path="memory-bank/productContext.md")
Read(file_path="memory-bank/systemPatterns.md")
Read(file_path="memory-bank/techContext.md")
Read(file_path="memory-bank/activeContext.md")
Read(file_path="memory-bank/progress.md")

# Search long-term memory by keywords
rg -n "{relevant keywords}" memory-bank/longTermMemory.md
```

### Beads ↔ Memory Bank Interlock

When creating/updating Beads issues with certain labels, the AI MUST also update Memory Bank:

| Beads Label | Also Update in Memory Bank |
|-------------|---------------------------|
| `lesson` | `activeContext.md` + `systemPatterns.md`/`techContext.md` if durable |
| `pitfall`, `incident` | `progress.md` (Known Issues) + `activeContext.md` |
| `decision` | `systemPatterns.md` + `activeContext.md` |
| `perf` | `systemPatterns.md` + `techContext.md` |
| `architecture` | `systemPatterns.md` |

---

## 3. Claude Rules (`.claude/rules/`) — Behavior Instructions

### What It Is

Modular instruction files that are **auto-loaded by Claude Code**. Rules can be scoped to specific file patterns, so they only activate when relevant.

### Directory Structure

```
.claude/rules/
├── README.md                 # Index of all rules
├── self-correction.md        # Global: turn guidance into rules
├── clinerules.md            # Global: durable memory workflow
└── rust/
│   ├── clean-code.md        # Scoped: **/*.rs
│   ├── debugging.md         # Scoped: **/*.rs
│   ├── logging.md           # Scoped: **/*.rs
│   ├── rewrite-guidelines.md
│   ├── state-persistence.md
│   └── unifying-api.md
└── streaming/
    └── operators.md         # Scoped: streaming/**/*
```

### Path Scoping with YAML Frontmatter

Rules can be scoped to only activate for certain files:

```yaml
---
paths: "**/*.rs"
---

# Rust Debugging Instructions

This rule only activates when working on Rust files...
```

### Example Rules

| Rule File | Scope | Purpose |
|-----------|-------|---------|
| `self-correction.md` | Global | Turn repeatable guidance into rules |
| `rust/debugging.md` | `**/*.rs` | Systematic debugging methodology (545 lines) |
| `rust/logging.md` | `**/*.rs` | Hot-path-safe logging guidelines |
| `streaming/operators.md` | `streaming/**/*` | Streaming operator patterns |

### Self-Correction Loop

The rules system is designed to **improve itself**:

1. When something goes wrong → create a lesson in Beads
2. If the lesson is reusable → add to Memory Bank
3. If it's repeatable guidance → codify in `.claude/rules/`
4. If a rule becomes wrong or stale → fix the rule

This creates a **compounding knowledge base** where every bug, incident, and lesson makes the AI agent better over time.

---

## The Mandatory Workflow

### Task Start Sequence

When an AI agent starts any task, it MUST follow this exact sequence:

```
1. ACKNOWLEDGE
   "I HAVE READ CLAUDE.MD"

2. CREATE BEADS ISSUE (before ANY planning)
   bd create "Task: {description}" --type task -p 2 --json
   # Returns: {"id": "sysls-xxxx", ...}

3. MEMORY BANK RECALL
   - Read ALL 6 core memory-bank files
   - Search longTermMemory.md by keywords
   - Extract ≥3 guardrails from past work

4. BEADS RECALL
   bd list --status in_progress --json
   bd search --label-any lesson,pitfall,incident "{keywords}" --limit 10
   # Skim relevant results: bd show {id}

5. STATE TASK AND APPROACH
   **Beads Issue:** sysls-xxxx
   **Task:** {what I understand}
   **Approach:** {brief plan}
```

### During Work: Real-Time Updates

Updates must happen **immediately when discoveries occur** — not deferred to "end of task":

```bash
# After EVERY action, update Beads
bd update sysls-xxxx --notes "
### Iteration N
OBSERVATION: {what I saw}
ACTION: {what I did}
OUTCOME: {result}
NEXT: {next step}
"

# When discoveries occur, also update Memory Bank immediately
# - activeContext.md for new learnings
# - progress.md for known issues
# - longTermMemory.md for noteworthy items
```

### The Dual-Write Rule

**"If you touch Beads, you touch Memory. No exceptions."**

Every Beads interaction MUST simultaneously update Memory Bank:

| Beads Command | Also Update |
|---------------|-------------|
| `bd create` | LTM entry + activeContext (if significant) |
| `bd update` | LTM entry (if noteworthy) + activeContext (if discovery) |
| `bd close` | LTM entry + activeContext + progress |
| `bd dep add` | LTM entry (if blocking/significant) |

### Task Completion Checklist

Before closing a task, verify:

- [ ] Tests pass: `cargo test --workspace`
- [ ] Lints clean: `cargo clippy --workspace -- -D warnings`
- [ ] Formatted: `cargo fmt`
- [ ] Discoveries captured: All bugs/TODOs/decisions filed with `discovered-from` links
- [ ] Lessons logged: Non-trivial fixes have a `lesson` issue
- [ ] Memory Bank updated: `activeContext.md` + `progress.md` reflect reality
- [ ] Long-term memory updated: Noteworthy items appended to `longTermMemory.md`
- [ ] Self-correction applied: Repeatable guidance added to `.claude/rules/`
- [ ] Beads issue closed with summary

---

## Compaction Recovery

When an AI agent's context is wiped (conversation reset, compaction), it recovers by:

```
STOP. YOUR MEMORY WAS WIPED.

1. Read CLAUDE.md
2. Read memory-bank/projectbrief.md
3. Read memory-bank/productContext.md
4. Read memory-bank/systemPatterns.md
5. Read memory-bank/techContext.md
6. Read memory-bank/activeContext.md
7. Read memory-bank/progress.md
8. Search: rg -n "{keywords}" memory-bank/longTermMemory.md
9. Run: bd list --status in_progress --json
10. Run: bd show {issue-id}
11. State: "RECOVERY COMPLETE - working on: {issue IDs}"

Do NOT proceed until step 11 is done.
```

This ensures the agent can resume work with full context even after a complete memory wipe.

---

## Priority Hierarchy

The system enforces a strict priority order:

| Priority | Rule |
|----------|------|
| **0** | **MEMORY SYSTEM** — Read before planning, write after every action |
| 1 | SAFETY — Never delete/move files outside `.tmp` without permission |
| 2 | CORRECTNESS — All tests must pass |
| 3 | COMPLETENESS — Finish tasks fully, do not give up |
| 4 | AUTONOMOUS — Never stop to ask "what next?" — debug and fix until done |

---

## Anti-Patterns (What NOT to Do)

- ❌ Working without creating a Beads issue first
- ❌ Saying "will create issue after planning" — CREATE IT FIRST
- ❌ Creating issues but not updating them
- ❌ Discovering a bug/TODO and "remembering it for later" instead of `bd create`
- ❌ Fixing something non-trivial without creating a `lesson` issue
- ❌ Creating discoveries without `discovered-from` linking
- ❌ Deferring documentation to "end of task" — update in real-time
- ❌ Any Beads interaction without simultaneous Memory Bank update
- ❌ Treating Memory Bank as optional

---

## Summary Table

| Component | Location | Role | Persistence |
|-----------|----------|------|-------------|
| CLAUDE.md | `/CLAUDE.md` | Entry point, priorities, workflow | Git-tracked |
| Beads | `/.beads/` | Event log, audit trail, task tracking | Git-tracked (JSONL) |
| Memory Bank | `/memory-bank/` | Curated project context | Git-tracked |
| Claude Rules | `/.claude/rules/` | Path-scoped behavior instructions | Git-tracked |

---

## Why This System Exists

AI coding agents have a fundamental problem: **they forget everything between sessions**. This system solves that by:

1. **Externalizing memory** — Everything is written to files, not kept in context
2. **Structured retrieval** — Labels, keywords, and search make finding past work easy
3. **Mandatory workflow** — The AI can't skip memory operations
4. **Self-improvement** — Lessons become rules that improve future behavior
5. **Git-native** — Memory travels with the code and is version-controlled

The result is an AI agent that **never starts from scratch** — it always has access to project context, past lessons, and established patterns, even across conversation resets.
