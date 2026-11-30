use super::*;

#[cfg(test)]
mod tests {
    use super::*;

    // --- usage token parsing ---

    #[test]
    fn test_usage_from_trailing_chunk() {
        // OpenAI sends usage in a trailing chunk where choices:[] — the Done
        // event must carry the token counts from that chunk, not zeros.
        let mut state = StreamState::new();

        // chunk 1: finish_reason + text delta, no usage
        let chunk1 = r#"{"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}"#;
        let events = parse_sse_chunk(chunk1, &mut state, false);
        // TextDelta is emitted immediately; Done is deferred.
        assert!(
            events.iter().all(|e| !matches!(e, LlmEvent::Done { .. })),
            "Done should be deferred, not emitted with finish_reason chunk"
        );
        assert!(state.pending_done.is_some());

        // chunk 2: trailing usage-only chunk (choices:[])
        let chunk2 = r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#;
        let events2 = parse_sse_chunk(chunk2, &mut state, false);
        assert!(events2.is_empty());
        assert_eq!(state.input_tokens, 10);
        assert_eq!(state.output_tokens, 5);

        // [DONE] — flush with final counts
        let done = state.flush_done().expect("pending_done should be Some");
        match done {
            LlmEvent::Done { stop_reason, usage } => {
                assert_eq!(stop_reason, StopReason::EndTurn);
                assert_eq!(usage.input_tokens, 10);
                assert_eq!(usage.output_tokens, 5);
            }
            other => panic!("expected Done, got {other:?}"),
        }
    }

    #[test]
    fn test_usage_in_finish_chunk() {
        // Some providers/models include usage in the same chunk as finish_reason.
        // Counts should still be correct after flush.
        let mut state = StreamState::new();

        // No text delta here, only finish_reason + usage in the same chunk.
        let chunk =
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":3}}"#;
        let events = parse_sse_chunk(chunk, &mut state, false);
        assert!(
            events.iter().all(|e| !matches!(e, LlmEvent::Done { .. })),
            "Done should be deferred even when usage is in the finish chunk"
        );
        assert_eq!(state.output_tokens, 3);

        let done = state.flush_done().unwrap();
        match done {
            LlmEvent::Done { usage, .. } => {
                assert_eq!(usage.output_tokens, 3);
            }
            other => panic!("expected Done, got {other:?}"),
        }
    }

    #[test]
    fn deepseek_cache_hit_tokens_are_an_input_subset() {
        let mut state = StreamState::new();

        let chunk = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":693,"completion_tokens":102,"total_tokens":795,"prompt_tokens_details":{"cached_tokens":512},"completion_tokens_details":{"reasoning_tokens":44},"prompt_cache_hit_tokens":512,"prompt_cache_miss_tokens":181}}"#;
        let _ = parse_sse_chunk(chunk, &mut state, false);

        assert_eq!(state.input_tokens, 693);
        assert_eq!(state.output_tokens, 102);
        assert_eq!(state.cache_read_tokens, 512);

        let done = state.flush_done().unwrap();
        match done {
            LlmEvent::Done { usage, .. } => {
                assert_eq!(usage.input_tokens, 693);
                assert_eq!(usage.output_tokens, 102);
                assert_eq!(usage.cache_read_tokens, 512);
            }
            other => panic!("expected Done, got {other:?}"),
        }
    }

    #[test]
    fn kimi_top_level_cached_tokens_are_an_input_subset() {
        let mut state = StreamState::new();

        let chunk = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":19,"completion_tokens":21,"total_tokens":40,"cached_tokens":10}}"#;
        let _ = parse_sse_chunk(chunk, &mut state, false);

        assert_eq!(state.input_tokens, 19);
        assert_eq!(state.output_tokens, 21);
        assert_eq!(state.cache_read_tokens, 10);
    }

    #[test]
    fn usage_with_prompt_tokens_details_cached() {
        // OpenAI standard: prompt_tokens already includes cached_tokens (it's the total)
        // prompt_tokens_details.cached_tokens is informational only
        let mut state = StreamState::new();

        let chunk = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000000,"completion_tokens":100,"prompt_tokens_details":{"cached_tokens":999000}}}"#;
        let _ = parse_sse_chunk(chunk, &mut state, false);

        // prompt_tokens is already the full total for OpenAI
        assert_eq!(state.input_tokens, 1_000_000);
        assert_eq!(state.output_tokens, 100);
        assert_eq!(state.cache_read_tokens, 999_000);
    }

    /// Usage of one chat-completions block after the deferred `Done`.
    fn usage_of(usage: &str) -> TokenUsage {
        let mut state = StreamState::new();
        let chunk = format!(r#"{{"choices":[{{"delta":{{}},"finish_reason":"stop"}}],"usage":{usage}}}"#);
        let _ = parse_sse_chunk(&chunk, &mut state, false);
        match state.flush_done() {
            Some(LlmEvent::Done { usage, .. }) => usage,
            other => panic!("expected Done, got {other:?}"),
        }
    }

    #[test]
    fn nested_cache_write_tokens_are_captured() {
        // Captured from Moonshot through a LiteLLM gateway.
        let usage = usage_of(
            r#"{"prompt_tokens":6122,"completion_tokens":38,"total_tokens":6160,"prompt_tokens_details":{"cached_tokens":0,"cache_write_tokens":5888}}"#,
        );
        assert_eq!(usage.cache_creation_tokens, 5888);
        assert_eq!(usage.cache_read_tokens, 0);
        assert_eq!(usage.input_tokens, 6122);
        assert_eq!(usage.output_tokens, 38);
    }

    #[test]
    fn top_level_cache_creation_tokens_are_captured() {
        let usage = usage_of(
            r#"{"prompt_tokens":900,"completion_tokens":5,"total_tokens":905,"cache_creation_input_tokens":700}"#,
        );
        assert_eq!(usage.cache_creation_tokens, 700);
        assert_eq!(usage.output_tokens, 5);
    }

    #[test]
    fn cache_write_folded_into_completion_tokens_is_split_back_out() {
        // Captured: Claude through a LiteLLM gateway, first call then a call
        // that both reads the cache and extends it.
        let first = usage_of(r#"{"prompt_tokens":9462,"completion_tokens":9493,"total_tokens":9494}"#);
        assert_eq!(first.cache_creation_tokens, 9461);
        assert_eq!(first.output_tokens, 32);

        let mixed = usage_of(
            r#"{"prompt_tokens":13978,"completion_tokens":4548,"total_tokens":14010,"prompt_tokens_details":{"cached_tokens":9461}}"#,
        );
        assert_eq!(mixed.cache_read_tokens, 9461);
        assert_eq!(mixed.cache_creation_tokens, 4516);
        assert_eq!(mixed.output_tokens, 32);
    }

    #[test]
    fn consistent_totals_are_never_rewritten() {
        // Ordinary block, a total that includes hidden reasoning tokens, and a
        // total that leaves the cached tokens out.
        for (block, output) in [
            (r#"{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}"#, 20),
            (r#"{"prompt_tokens":100,"completion_tokens":20,"total_tokens":180}"#, 20),
            (
                r#"{"prompt_tokens":1000,"completion_tokens":700,"total_tokens":1100,"prompt_tokens_details":{"cached_tokens":600}}"#,
                700,
            ),
        ] {
            let usage = usage_of(block);
            assert_eq!(usage.output_tokens, output, "{block}");
            assert_eq!(usage.cache_creation_tokens, 0, "{block}");
        }
    }

    #[test]
    fn usage_without_cache_fields_unchanged() {
        // Provider that only sends prompt_tokens (no cache fields)
        let mut state = StreamState::new();

        let chunk = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":50000,"completion_tokens":200}}"#;
        let _ = parse_sse_chunk(chunk, &mut state, false);

        assert_eq!(state.input_tokens, 50_000);
        assert_eq!(state.output_tokens, 200);
    }

    #[test]
    fn tool_calls_with_stop_finish_reason() {
        // Gemini uses finish_reason:"stop" even when tool_calls are present.
        // The accumulated tool calls must still be emitted.
        let mut state = StreamState::new();

        // chunk 1: tool call delta (name + partial args)
        let chunk1 = r#"{"choices":[{"delta":{"role":"assistant","tool_calls":[{"extra_content":{},"function":{"arguments":"{\"skill\":\"test\",\"args\":\"hello\"}","name":"Skill"},"id":"call_abc123","type":"function"}]},"index":0}]}"#;
        let events1 = parse_sse_chunk(chunk1, &mut state, false);
        assert!(events1.is_empty(), "no events until finish_reason");
        assert_eq!(state.tool_calls.len(), 1);
        assert_eq!(state.tool_calls[0].name, "Skill");

        // chunk 2: finish_reason:"stop" (not "tool_calls")
        let chunk2 = r#"{"choices":[{"delta":{"role":"assistant"},"finish_reason":"stop","index":0}],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}"#;
        let events2 = parse_sse_chunk(chunk2, &mut state, false);

        // Tool call should be emitted
        let tool_events: Vec<_> = events2
            .iter()
            .filter(|e| matches!(e, LlmEvent::ToolUse { .. }))
            .collect();
        assert_eq!(tool_events.len(), 1, "tool call should be emitted on stop");
        if let LlmEvent::ToolUse { id, name, input, .. } = &tool_events[0] {
            assert_eq!(id, "call_abc123");
            assert_eq!(name, "Skill");
            assert_eq!(input["skill"], "test");
        }

        // Done should be deferred with ToolUse stop reason
        let done = state.flush_done().unwrap();
        match done {
            LlmEvent::Done { stop_reason, .. } => {
                assert_eq!(stop_reason, StopReason::ToolUse);
            }
            other => panic!("expected Done with ToolUse, got {other:?}"),
        }

        assert!(state.tool_calls.is_empty(), "tool calls should be drained");
    }

    #[test]
    fn tool_call_placeholder_empty_object_then_streamed_args() {
        // Regression: some OpenAI-compatible gateways (LiteLLM fronting
        // DeepSeek/Kimi reasoning models) emit a complete placeholder "{}" in
        // the first tool_call delta, then stream the real arguments char-by-char
        // in later deltas. Naive concatenation yields `{}{"skill":"..."}` which
        // is invalid JSON and was being silently downgraded to empty params,
        // causing the tool to fail with "missing field". The parser must discard
        // the placeholder and end up with the real arguments.
        let mut state = StreamState::new();

        // delta 1: id + name + a COMPLETE placeholder object "{}"
        let c1 = r#"{"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_00","type":"function","function":{"name":"Skill","arguments":"{}"}}]},"index":0}]}"#;
        parse_sse_chunk(c1, &mut state, false);

        // deltas 2..: the real arguments streamed in fragments
        for frag in [
            "{", "\"", "skill", "\"", ": ", "\"", "office", "cli", "-d", "oc", "x", "\"", "}",
        ] {
            let chunk = format!(
                r#"{{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"function":{{"arguments":"{}"}}}}]}},"index":0}}]}}"#,
                frag.replace('"', "\\\"")
            );
            parse_sse_chunk(&chunk, &mut state, false);
        }

        let finish = r#"{"choices":[{"delta":{},"finish_reason":"tool_calls","index":0}]}"#;
        let events = parse_sse_chunk(finish, &mut state, false);

        let tool = events
            .iter()
            .find_map(|e| match e {
                LlmEvent::ToolUse { name, input, .. } => Some((name.clone(), input.clone())),
                _ => None,
            })
            .expect("a ToolUse event must be emitted");
        assert_eq!(tool.0, "Skill");
        assert_eq!(
            tool.1["skill"], "officecli-docx",
            "placeholder {{}} must be discarded and real args parsed, got: {}",
            tool.1
        );
    }

    #[test]
    fn tool_call_genuine_empty_object_preserved() {
        // A tool with no parameters legitimately sends a single "{}" and nothing
        // more. That must be preserved as an empty object, not corrupted.
        let mut state = StreamState::new();
        let c1 = r#"{"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_np","type":"function","function":{"name":"NoParams","arguments":"{}"}}]},"index":0}]}"#;
        parse_sse_chunk(c1, &mut state, false);
        let finish = r#"{"choices":[{"delta":{},"finish_reason":"tool_calls","index":0}]}"#;
        let events = parse_sse_chunk(finish, &mut state, false);
        let input = events
            .iter()
            .find_map(|e| match e {
                LlmEvent::ToolUse { input, .. } => Some(input.clone()),
                _ => None,
            })
            .expect("a ToolUse event must be emitted");
        assert!(input.is_object() && input.as_object().unwrap().is_empty());
    }

    // F1-9
    #[test]
    fn test_empty_name_toolcall_still_emitted_to_history() {
        let mut state = StreamState::new();

        let chunk1 = r#"{"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_x","type":"function","function":{"name":"","arguments":"{}"}}]},"index":0}]}"#;
        let events1 = parse_sse_chunk(chunk1, &mut state, false);
        assert!(events1.is_empty(), "no events until finish_reason");

        let chunk2 = r#"{"choices":[{"delta":{},"finish_reason":"tool_calls","index":0}]}"#;
        let events2 = parse_sse_chunk(chunk2, &mut state, false);

        let tool_use_name = events2.iter().find_map(|event| match event {
            LlmEvent::ToolUse { name, .. } => Some(name.clone()),
            _ => None,
        });

        assert_eq!(
            tool_use_name,
            Some(String::new()),
            "empty-name tool_call must still be emitted and recorded as-is"
        );
    }

    #[test]
    fn stop_without_tool_calls_unchanged() {
        // Standard stop without tool calls should still produce EndTurn.
        let mut state = StreamState::new();

        let chunk = r#"{"choices":[{"delta":{"content":"done"},"finish_reason":"stop","index":0}]}"#;
        let events = parse_sse_chunk(chunk, &mut state, false);

        let text_events: Vec<_> = events.iter().filter(|e| matches!(e, LlmEvent::TextDelta(_))).collect();
        assert_eq!(text_events.len(), 1);

        let done = state.flush_done().unwrap();
        match done {
            LlmEvent::Done { stop_reason, .. } => {
                assert_eq!(stop_reason, StopReason::EndTurn);
            }
            other => panic!("expected Done with EndTurn, got {other:?}"),
        }
    }

    #[test]
    fn test_auto_tool_id_generates_id_when_empty() {
        let mut state = StreamState::new();

        // Simulate a provider that returns tool_calls without an id field
        let chunk = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"get_weather","arguments":"{\"city\":\"Beijing\"}"}}]},"finish_reason":"tool_calls","index":0}]}"#;
        let events = parse_sse_chunk(chunk, &mut state, true);

        let tool_use = events
            .iter()
            .find(|e| matches!(e, LlmEvent::ToolUse { .. }))
            .expect("should emit ToolUse event");

        if let LlmEvent::ToolUse { id, name, .. } = tool_use {
            assert!(!id.is_empty(), "id should be auto-generated, not empty");
            assert!(id.starts_with("call_"), "id should have call_ prefix");
            assert_eq!(name, "get_weather");
        }
    }

    #[test]
    fn test_auto_tool_id_preserves_existing_id() {
        let mut state = StreamState::new();

        let chunk = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_existing_123","function":{"name":"read_file","arguments":"{}"}}]},"finish_reason":"tool_calls","index":0}]}"#;
        let events = parse_sse_chunk(chunk, &mut state, true);

        let tool_use = events
            .iter()
            .find(|e| matches!(e, LlmEvent::ToolUse { .. }))
            .expect("should emit ToolUse event");

        if let LlmEvent::ToolUse { id, .. } = tool_use {
            assert_eq!(id, "call_existing_123", "existing id should be preserved");
        }
    }

    #[test]
    fn test_auto_tool_id_disabled_keeps_empty() {
        let mut state = StreamState::new();

        let chunk = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"get_weather","arguments":"{}"}}]},"finish_reason":"tool_calls","index":0}]}"#;
        let events = parse_sse_chunk(chunk, &mut state, false);

        let tool_use = events
            .iter()
            .find(|e| matches!(e, LlmEvent::ToolUse { .. }))
            .expect("should emit ToolUse event");

        if let LlmEvent::ToolUse { id, .. } = tool_use {
            assert!(id.is_empty(), "id should remain empty when auto_tool_id is disabled");
        }
    }

    // --- in-stream error frames ---

    #[test]
    fn error_frame_is_recorded_and_emits_no_events() {
        let mut state = StreamState::new();

        let chunk = r#"{"error":{"code":500,"message":"upstream exploded"}}"#;
        let events = parse_sse_chunk(chunk, &mut state, false);

        assert!(events.is_empty());
        let error = state.take_stream_error().expect("error frame should be recorded");
        assert!(matches!(
            error,
            ProviderError::Api { status: 500, message } if message == "upstream exploded"
        ));
        assert!(state.take_stream_error().is_none(), "take should consume the error");
    }

    #[test]
    fn error_frame_without_status_is_recorded_as_parse_error() {
        let mut state = StreamState::new();

        let chunk = r#"{"error":{"message":"upstream exploded"}}"#;
        let events = parse_sse_chunk(chunk, &mut state, false);

        assert!(events.is_empty());
        assert!(matches!(
            state.take_stream_error().expect("error frame should be recorded"),
            ProviderError::Parse(_)
        ));
    }

    #[test]
    fn null_error_field_is_not_treated_as_an_error() {
        // Some gateways include `"error": null` in normal chunks.
        let mut state = StreamState::new();

        let chunk = r#"{"error":null,"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#;
        let events = parse_sse_chunk(chunk, &mut state, false);

        assert!(matches!(&events[0], LlmEvent::TextDelta(text) if text == "hi"));
        assert!(state.take_stream_error().is_none());
    }

    // --- reasoning field compatibility ---

    #[test]
    fn reasoning_field_is_mapped_to_thinking_delta() {
        // OpenAI-compatible gateways may stream reasoning under `reasoning`
        // instead of `reasoning_content`.
        let mut state = StreamState::new();

        let chunk = r#"{"choices":[{"delta":{"reasoning":"thinking..."},"finish_reason":null}]}"#;
        let events = parse_sse_chunk(chunk, &mut state, false);

        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], LlmEvent::ThinkingDelta(text) if text == "thinking..."));
    }

    #[test]
    fn empty_reasoning_content_placeholder_does_not_shadow_reasoning() {
        // Some gateways send `reasoning_content: ""` in every chunk alongside
        // the real `reasoning` payload; the empty placeholder must not
        // short-circuit the fallback.
        let mut state = StreamState::new();

        let chunk =
            r#"{"choices":[{"delta":{"reasoning_content":"","reasoning":"real thinking"},"finish_reason":null}]}"#;
        let events = parse_sse_chunk(chunk, &mut state, false);

        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], LlmEvent::ThinkingDelta(text) if text == "real thinking"));
    }

    #[test]
    fn reasoning_content_takes_precedence_over_reasoning() {
        let mut state = StreamState::new();

        let chunk =
            r#"{"choices":[{"delta":{"reasoning_content":"primary","reasoning":"secondary"},"finish_reason":null}]}"#;
        let events = parse_sse_chunk(chunk, &mut state, false);

        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], LlmEvent::ThinkingDelta(text) if text == "primary"));
    }
}
