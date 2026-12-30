# ThinkFrame AI - Implementation Tasks

## Backend Consolidation
- [x] Centralize generation lifecycle management
- [x] Eliminate duplicate business logic between api.py and server.py (if they exist)
- [x] Create thin adapter for legacy compatibility if needed
- [x] Fix main.py duplicate _generate_with_model methods (removed 3 duplicates)
- [x] Fix main.py relative imports for standalone execution

## Generation Lifecycle Management
- [x] Implement centralized generation registry with complete lifecycle states (StreamingManager)
- [x] Ensure terminal transitions are idempotent
- [x] Prevent state corruption between concurrent requests
- [x] Implement request-specific synchronization

## Event-Driven Synchronization
- [x] Verify no unnecessary polling (already implemented)
- [x] Ensure event-driven communication for all generation states (StreamEvent callbacks)

## Streaming Markdown Correction
- [ ] Verify Markdown pipeline handles all edge cases:
  - Fences split across chunks
  - Multiple code blocks
  - Inline code
  - Literal Markdown examples
  - Incomplete fences
  - Nested formatting
  - Interrupted responses
  - Token-limit termination

## Adaptive Response Budgets
- [x] Verify dynamic budget calculation is working correctly (GenerationManager)
- [x] Test with various intent types and complexities
- [x] Ensure reasoning tokens are accounted for separately

## Context Intelligence
- [x] Implement token-aware context selection (already implemented)
- [x] Verify relevance-aware selection is working
- [x] Test with various conversation scenarios

## Semantic Memory Retrieval
- [x] Integrate sentence-transformers/all-MiniLM-L6-v2 (semantic_memory.py)
- [x] Modify memory retrieval to use semantic similarity (MemoryManager.semantic_search)
- [x] Combine semantic and keyword relevance (hybrid_search)
- [x] Test cross-conversation memory retrieval

## Keyset Pagination
- [ ] Verify cursor predicate includes all ordering fields
- [ ] Test deterministic ordering and stable decoding
- [ ] Implement duplicate prevention

## Internal Conversation Isolation
- [ ] Verify internal conversations are excluded from:
  - Sidebar history
  - Search
  - Recent conversations
  - Projects
  - Memory retrieval
  - Context retrieval
  - Recommendations
  - User exports

## GPU Resource Orchestration
- [x] Implement model residency tracking (GPUResourceManager.is_model_resident)
- [x] Track actual inference activity (active_allocations)
- [x] Implement context-aware memory estimation (get_context_aware_memory_estimate)
- [x] Manage GPU allocation admission and reservation (reserve_gpu_resources)
- [x] Handle request queuing and resource reservation
- [x] Implement cancellation cleanup (release_gpu_resources)
- [ ] Manage image generation resource handoff
- [ ] Coordinate vision processing resources
- [x] Implement controlled CPU fallback (safe_model_switch)
- [x] Prevent conflicting GPU allocations (lock-based protection)

## GPU Resource Orchestration (Extended)
- [x] Added load_model(), get_model(), unload_model(), unload_all() methods
- [x] Added context manager support for model access
- [x] Integrated with main.py ThinkFrameAI orchestrator

## Vision and Attachment Corrections
- [ ] Ensure attachment context is associated with originating message
- [ ] Only include attachment information when relevant
- [ ] For image analysis:
  - Select compatible vision model and projector
  - Process uploaded image
  - Provide resulting information to response pipeline
  - Accurately communicate unsupported capabilities

## Scroll-to-Bottom Correction
- [ ] Verify button targets correct scroll container
- [ ] Ensure one click reaches latest content
- [ ] Verify clicking restores streaming follow behavior
- [ ] Confirm manual upward scrolling suspends automatic following
- [ ] Verify button disappears when bottom reached
- [ ] Verify composer expansion updates scroll boundary
- [ ] Ensure final response actions remain accessible
- [ ] Verify conversation switching restores appropriate scroll state
- [ ] Confirm response completion doesn't cause unexpected scrolling
- [ ] Review force argument in handleAutoScroll()

## Shared Custom Tooltips
- [ ] Implement shared tooltip component
- [ ] Apply consistently to all specified elements:
  - Sidebar controls
  - Generation indicators
  - Composer attachment button
  - Scroll-to-bottom button
  - Response actions
  - Header controls
  - Navigation icons
  - Collapsed sidebar
- [ ] Ensure theme-aware appearance and compact typography
- [ ] Handle viewport-aware positioning without clipping
- [ ] Implement keyboard accessibility
- [ ] Implement escape dismissal where applicable
- [ ] Remove duplicate native tooltips when shared tooltip is active

## Collapsed Sidebar Architecture
- [x] Implement coherent expanded/collapsed layouts (CollapsedSidebar class)
- [x] Ensure collapsed shows compact icon navigation and sidebar expansion control
- [x] Prevent clipped conversation rows
- [x] Eliminate history scrollbar
- [x] Remove orphaned arrows
- [x] Eliminate hidden interactive elements intercepting clicks
- [x] Fixed massive code duplication (30+ duplicate toggle_expand methods removed)
- [ ] Ensure expanded shows full navigation, history, project navigation, workspace controls
- [ ] Persist selected sidebar state appropriately
- [ ] Ensure main conversation layout recalculates correctly

## Responsive Application Shell
- [ ] Preserve 860px conversation width as desktop maximum
- [ ] Use responsive sizing instead of fixed width
- [ ] Maintain consistent alignment for all UI elements
- [ ] Ensure header remains accessible
- [ ] Ensure composer remains visible
- [ ] Ensure disclaimer is fully visible
- [ ] Ensure conversation area scrolls independently
- [ ] Prevent horizontal page overflow
- [ ] Prevent clipped controls
- [ ] Prevent unnecessary vertical whitespace
- [ ] Ensure mobile layouts remain usable

## Application-Wide Functional Inspection
- [ ] Inspect dashboard
- [ ] Inspect conversation starters
- [ ] Inspect chat history
- [ ] Inspect search chats
- [ ] Inspect library
- [ ] Inspect apps and integrations
- [ ] Inspect projects
- [ ] Inspect workspace
- [ ] Inspect settings
- [ ] Inspect appearance
- [ ] Inspect personalization
- [ ] Inspect memory
- [ ] Inspect attachments
- [ ] Inspect image generation
- [ ] Inspect image understanding
- [ ] Inspect microphone
- [ ] Inspect read aloud
- [ ] Inspect conversation editing
- [ ] Inspect regeneration
- [ ] Inspect retry
- [ ] Inspect branching
- [ ] Inspect sharing
- [ ] Inspect export
- [ ] Inspect feedback
- [ ] Inspect menus and dialogs
- [ ] Inspect tooltips

## Final Implementation Report
- [ ] Complete comprehensive report with evidence for each requirement
- [ ] Document implementation status for each requirement
- [ ] List remaining limitations and blockers
- [ ] Document modified source files
- [ ] Document removed obsolete implementations