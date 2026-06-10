# S09 Memory Design

## Goal

Implement the root `learn-claude-code/s09_memory` tutorial in the existing modular `my-agent` harness. The feature adds persistent, cross-session memory while preserving the S01-S08 tool loop, hooks, skills, subagent, and context compaction work already implemented.

## Scope

This design covers S09 only:

- Add filesystem-backed memory under `.memory/`.
- Keep `.memory/MEMORY.md` as a cheap index.
- Store individual memories as Markdown files with frontmatter.
- Load relevant memory content into the current user turn on demand.
- Extract new memory after each completed user turn.
- Consolidate memory files when a threshold is reached.

This design does not implement S10 system prompt composition, production-grade async memory prefetch, Team Memory, Session Memory, file locks, or Claude Code's full Dream gate stack.

## Tutorial Alignment

The new tutorial uses a file-backed memory system:

- `.memory/MEMORY.md` contains one index line per memory.
- `.memory/*.md` files use frontmatter fields `name`, `description`, and `type`.
- Valid memory types are `user`, `feedback`, `project`, and `reference`.
- `build_system()` injects the memory index into the system prompt.
- `load_memories(messages)` selects relevant files and injects their full content into the current user turn.
- `extract_memories(messages)` runs when the model stops, based on the pre-compression message snapshot.
- `consolidate_memories()` runs when memory file count reaches the tutorial threshold.

The implementation will preserve these mechanics but place them into reusable modules rather than copying the tutorial's single-file script.

## Architecture

Add `my_agent/core/memory.py` with a `MemoryManager` class and a `MemoryConfig` dataclass.

`MemoryManager` owns:

- `memory_dir`: defaults to `.memory` under the workspace root.
- `index_path`: `.memory/MEMORY.md`.
- `selection_provider`: optional `ChatProvider` used for relevant-memory side queries.
- `extraction_provider`: optional `ChatProvider` used for memory extraction and consolidation.
- File parsing, slug creation, index rebuild, relevant-memory selection, loading, extraction, and consolidation.

The manager will expose these methods:

- `write_memory_file(name, mem_type, description, body) -> Path`
- `rebuild_index() -> None`
- `read_memory_index() -> str`
- `list_memory_files() -> list[MemoryFile]`
- `read_memory_file(filename) -> str | None`
- `select_relevant_memories(messages, max_items=5) -> list[str]`
- `load_memories(messages) -> str`
- `extract_memories(messages) -> int`
- `consolidate_memories() -> int | None`
- `system_memory_section() -> str`

`MemoryFile` will be a small dataclass containing `filename`, `name`, `description`, `type`, and `body`.

## Agent Loop Integration

Extend `AgentLoop.__init__` with an optional `memory` argument.

At the start of `run()`:

1. Append the user's message to `messages`.
2. If memory is configured, compute `memory_turn` as the index of the current user message.
3. Load relevant memories using the unmodified message history.
4. Preserve `memory_turn` and loaded content for provider requests in this user turn.

Inside each model-call loop:

1. Capture `pre_compress` before compaction.
2. Run S08 compaction exactly as today.
3. Before `provider.create_message`, build `request_messages`.
4. If relevant memories were loaded and `memory_turn` is still valid, replace only that request copy's current user message content with:

   ```text
   <relevant_memories>
   ...
   </relevant_memories>

   original user content
   ```

5. Do not mutate persisted `history` with injected memory content.
6. When the model stops with no tool calls, call `memory.extract_memories(pre_compress)` and then `memory.consolidate_memories()`.

If compaction removes or replaces the original `memory_turn`, the loop will skip memory injection for that request. This avoids corrupting compacted history. The memory index is still present in the system prompt.

## System Prompt Integration

The current `AnthropicProvider` stores a fixed `system` string at construction time. S09 needs a fresh memory index in the system prompt at the start of each user turn.

To keep the change small:

- Add `MemoryManager.system_memory_section()` to return either an empty string or:

  ```text
  Memories available:
  - [name](file.md) - description

  Relevant memories are injected below. Respect user preferences from memory.
  When the user says 'remember' or expresses a clear preference, extract it as a memory.
  ```

- Add an optional `system_context` argument to `ChatProvider.create_message`.
- Update `AnthropicProvider.create_message()` to append `system_context` to `self.system` for that request only.
- Update `FakeProvider` to accept and record `system_context` for tests.
- `AgentLoop` passes `memory.system_memory_section()` into `provider.create_message()` when memory is configured.

This keeps provider ownership of system prompts while allowing the memory index to refresh per user turn.

## Memory Selection

Selection follows the tutorial:

1. Scan `.memory/*.md`, excluding `MEMORY.md`.
2. Build a numbered catalog using `name` and `description`.
3. Collect recent user text from the current messages.
4. Ask `selection_provider` to return a JSON array of selected indices.
5. Parse the first JSON array from the response text.
6. Cap selected files at `max_items`.
7. If the side query fails or returns invalid JSON, fall back to keyword matching against memory name and description.

When there is no recent user text or no memory files, selection returns an empty list.

## Memory Extraction

Extraction follows the tutorial:

1. Format the last 10 messages from `pre_compress`.
2. Include existing memory names and descriptions to reduce duplicates.
3. Ask `extraction_provider` to return a JSON array of objects:

   ```json
   [{"name": "...", "type": "user", "description": "...", "body": "..."}]
   ```

4. Accept only memories with a non-empty `description` and `body`.
5. Normalize invalid or missing `type` values to `user`.
6. Write files and rebuild the index after writes.
7. Return the number of new memories.

Extraction failures are non-fatal and return `0`, matching the tutorial's best-effort behavior.

## Consolidation

Consolidation follows the tutorial's simplified Dream behavior:

- `MemoryConfig.consolidate_threshold` defaults to `10`.
- If the number of memory files is below the threshold, do nothing.
- Otherwise send all memories to `extraction_provider` with a consolidation prompt.
- Parse returned JSON memory objects.
- Replace existing memory files, excluding `MEMORY.md`.
- Rebuild index.
- Return the number of consolidated memories.

This intentionally does not implement production locks or time/session gates.

## CLI Integration

`build_loop()` will create one extra `AnthropicProvider` for memory operations, with a text-only summarization/extraction system prompt. It will pass a `MemoryManager` into `AgentLoop`.

The CLI title changes from:

```text
my-agent s08: Context Compact
```

to:

```text
my-agent s09: Memory
```

The existing tool list remains unchanged:

- `bash`
- `read_file`
- `write_file`
- `edit_file`
- `glob`
- `todo_write`
- `task`
- `load_skill`
- `compact`

S09 tutorial code uses a smaller tool skeleton to focus on memory, but this project continues from the full S08 implementation.

## Testing Strategy

Tests will be added before implementation.

Memory module tests:

- Writing a memory file creates frontmatter and rebuilds `MEMORY.md`.
- Index excludes `MEMORY.md`.
- Filename slugging prevents path traversal.
- Listing memory files reads frontmatter and body.
- LLM selection parses JSON indices and caps results.
- Selection falls back to keyword matching when provider fails.
- `load_memories()` wraps selected files in `<relevant_memories>`.
- Extraction writes valid returned memories and ignores empty output.
- Consolidation replaces existing memory files only when threshold is reached.

Loop/provider tests:

- `AgentLoop` injects loaded memory into the request copy, not persistent history.
- `AgentLoop` passes the memory system section to the provider.
- `AgentLoop` calls extraction on stop using a pre-compression snapshot.
- Existing compaction, compact-tool, and todo behavior remains unchanged.

CLI tests:

- `build_loop()` configures a `MemoryManager`.
- The provider receives memory-aware system context per request rather than a permanently mutated history message.
- CLI title reflects S09.

Full verification remains:

Run from the `my-agent` directory:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest
git diff --check
```

## Risks And Constraints

- Memory extraction uses LLM calls and must be best-effort. Failures should never block the main agent loop.
- Injected memory content must not be written into `history`, or later compaction and extraction will duplicate memory.
- The memory index changes over time, so system prompt composition must be request-scoped.
- `.memory/` is runtime state and should not be committed by tests unless explicitly created under `tmp_path`.
- Existing user untracked files in the main workspace must remain untouched.
