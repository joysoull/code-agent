# S10 System Prompt Design

## Goal

Implement the root `learn-claude-code/s10_system_prompt` tutorial in the existing modular `my-agent` harness. The feature replaces the current hardcoded CLI provider prompt with runtime prompt assembly, prompt sections, real-state context, and deterministic in-process prompt caching while preserving all S01-S09 capabilities.

## Scope

This design covers S10 only:

- Add section-based system prompt assembly.
- Add a real-state prompt context derived from registered tools, workspace, skill catalog, and memory index.
- Add deterministic cache behavior using `json.dumps(..., sort_keys=True, ensure_ascii=False, default=str)`.
- Re-evaluate prompt context before each provider request, including after tool rounds.
- Keep S09 memory full-content injection unchanged.

This design does not implement S11 error recovery, Claude Code API-level prompt cache boundaries, `SYSTEM_PROMPT_DYNAMIC_BOUNDARY`, MCP prompt sections, output styles, coordinator mode, KAIROS/proactive modes, or user-context reminder injection.

## Tutorial Alignment

The new tutorial uses these mechanics:

- `PROMPT_SECTIONS` stores topic-keyed prompt fragments.
- `assemble_system_prompt(context)` selects and joins sections based on current runtime state.
- `get_system_prompt(context)` caches the assembled string with a deterministic JSON cache key.
- `update_context(context, messages)` reads real state, especially enabled tools, workspace, and `.memory/MEMORY.md`.
- The agent loop uses `get_system_prompt(context)` instead of a hardcoded `SYSTEM`.
- The prompt is re-evaluated after tool rounds because tool execution can change real state, such as creating `.memory/MEMORY.md`.

The modular implementation will preserve these mechanics while keeping provider-specific API logic inside providers and agent orchestration inside `AgentLoop`.

## Architecture

Add `my_agent/core/system_prompt.py` with a focused prompt assembly module.

The module will define:

- `PromptContext`: frozen dataclass with `workspace`, `enabled_tools`, `skills_catalog`, and `memory_index`.
- `PromptCacheStats`: small dataclass for tests and debugging, containing `assemblies` and `cache_hits`.
- `SystemPromptManager`: class that owns prompt sections, context derivation, deterministic caching, and optional diagnostics.

`SystemPromptManager` will expose:

- `update_context(messages=None) -> PromptContext`
- `assemble_system_prompt(context) -> str`
- `get_system_prompt(context) -> str`
- `invalidate_cache() -> None`

Constructor dependencies:

- `root: Path`
- `tool_names: Callable[[], list[str]]`
- `skills_catalog: Callable[[], str] | str`
- `memory: MemoryManager | None`
- `extra_sections: dict[str, str] | None`

The module is deliberately independent of `AnthropicProvider`, `ToolRegistry`, and concrete tools. It only consumes small callables and optional `MemoryManager`, which keeps it easy to test.

## Prompt Sections

S10 replaces one large hardcoded CLI prompt with stable sections:

- `identity`: `You are a coding agent at {workspace}. Act, don't explain.`
- `workspace`: `Working directory: {workspace}`
- `tools`: lists enabled tools from the real `ToolRegistry` definitions.
- `planning`: includes the existing `todo_write` guidance.
- `skills`: includes the current skill catalog only when non-empty.
- `subagent`: includes the existing `task` guidance only when `task` is registered.
- `permissions`: keeps the existing destructive-operation approval guidance.
- `memory`: included only when `MemoryManager.read_memory_index()` returns non-empty text.

The final prompt order is stable:

1. identity
2. workspace
3. tools
4. planning
5. skills
6. subagent
7. permissions
8. memory
9. extra sections, sorted by key

Stable ordering makes cache keys predictable and makes prompt diffs easier to review.

## Real-State Context

`SystemPromptManager.update_context()` will not inspect user text for keywords. It will derive context from real runtime state:

- `workspace`: `str(root)`
- `enabled_tools`: current registered tool names from `AgentLoop.registry.definitions()`
- `skills_catalog`: current `SkillRegistry.catalog()`
- `memory_index`: current `.memory/MEMORY.md` index via `MemoryManager.read_memory_index()`

The `messages` parameter exists for parity with the tutorial and future extension, but S10 will not use message keyword matching.

## Prompt Cache

`get_system_prompt(context)` will serialize `PromptContext` with deterministic JSON:

```python
json.dumps(asdict(context), sort_keys=True, ensure_ascii=False, default=str)
```

If the key equals the previous key and a prompt exists, it returns the cached prompt and increments `cache_hits`. Otherwise it calls `assemble_system_prompt(context)`, stores the key and prompt, and increments `assemblies`.

This is an in-process string assembly cache only. It does not claim Anthropic API prompt-cache behavior.

## Agent Loop Integration

Extend `AgentLoop.__init__` with an optional `system_prompt` argument.

Inside each provider request loop:

1. Capture `pre_compress` as S09 does today.
2. Run compaction exactly as today.
3. Build request messages with S09 memory full-content injection exactly as today.
4. If `system_prompt` is configured, compute:

   ```python
   prompt_context = self.system_prompt.update_context(messages)
   system_context = self.system_prompt.get_system_prompt(prompt_context)
   ```

5. Pass that `system_context` into `provider.create_message(...)`.

The context must be refreshed inside the while loop, not only once per user turn, because tool calls can create or update `.memory/MEMORY.md` before the next model request.

When no `system_prompt` is configured, `AgentLoop` keeps existing S09 behavior and passes the memory system section as request-scoped context. This preserves testability and backward compatibility.

## CLI Integration

`build_loop()` will stop embedding the full agent behavior prompt directly into `AnthropicProvider.system`.

Instead:

- Main `AnthropicProvider.system` becomes a minimal stable base such as `You are a coding agent.`
- `SkillRegistry` remains created in CLI.
- `MemoryManager` remains created in CLI.
- `SystemPromptManager` is created with:
  - `root=root`
  - `tool_names` callback from the final `AgentLoop` registry
  - `skills_catalog=skill_registry.catalog`
  - `memory=memory_manager`

Because `AgentLoop.registry` is built inside `AgentLoop.__init__`, the CLI will construct the loop first with tools and memory, then attach the prompt manager through either:

- passing a callback that closes over the tool list before loop creation, or
- setting `system_prompt` at construction time using a `tool_names` callback over the tool list itself.

The preferred implementation is to pass a `tool_names` callback over the final `tools` list before constructing the loop. This avoids mutating the loop after construction.

The CLI title changes from:

```text
my-agent s09: Memory
```

to:

```text
my-agent s10: System Prompt
```

The prompt changes from `s09 >>` to `s10 >>`.

## Relationship To S09 Memory

S09 has two memory prompt surfaces:

- Memory index in system context.
- Full selected memory content injected into the current user request copy.

S10 keeps both but moves the memory index into `SystemPromptManager`:

- `SystemPromptManager` includes `memory_index` only when `.memory/MEMORY.md` exists and is non-empty.
- `AgentLoop` continues to call `memory.load_memories(messages)` once per user turn for full relevant-memory injection.
- `AgentLoop` continues to call `memory.extract_memories(pre_compress)` and `memory.consolidate_memories()` when the model stops.

After S10, `MemoryManager.system_memory_section()` can remain for backward compatibility and tests, but the CLI path will use `SystemPromptManager` for the memory index.

## Testing Strategy

Tests will be added before implementation.

System prompt module tests:

- `assemble_system_prompt()` includes identity, workspace, enabled tools, and permissions.
- `assemble_system_prompt()` includes skills only when catalog is non-empty.
- `assemble_system_prompt()` includes subagent guidance only when `task` is enabled.
- `assemble_system_prompt()` includes memory only when memory index is non-empty.
- `get_system_prompt()` caches repeated equivalent contexts and reassembles when context changes.
- Cache key handles nested and non-ASCII context values deterministically.
- `update_context()` derives tool names and memory index from real callables/objects, not message keywords.

Loop tests:

- `AgentLoop` passes prompt-manager output as `system_context`.
- `AgentLoop` refreshes prompt context after a tool round before the next provider call.
- When no prompt manager is configured, existing S09 memory system section behavior remains.
- Existing memory request-copy injection and compaction behavior remain unchanged.

CLI tests:

- `build_loop()` configures `SystemPromptManager`.
- Main provider base system is minimal and no longer owns the full hardcoded S09 prompt.
- System prompt manager sees the full enabled tool list.
- CLI title and prompt reflect S10.

Full verification remains:

Run from the `my-agent` directory:

```powershell
& 'D:\ai-project\code-agent\my-agent\.venv\Scripts\python.exe' -m pytest
git diff --check
```

## Risks And Constraints

- The prompt manager must not duplicate full selected memories. Full memory content belongs in request-message injection, while the system prompt gets only the memory index.
- Context must be refreshed after tool rounds so newly created `.memory/MEMORY.md` can affect the next request.
- Provider implementations should remain unaware of prompt assembly details.
- Cache behavior must use deterministic serialization rather than Python `hash()`.
- Existing user untracked files in the main workspace must remain untouched.
