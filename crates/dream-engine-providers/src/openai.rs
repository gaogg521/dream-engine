use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::mpsc;

use dream_engine_types::llm::{LlmEvent, LlmRequest};
use dream_engine_types::message::{StopReason, TokenUsage};

use crate::composed::ComposedProvider;
use crate::error::provider_error_from_json_body;
use crate::openai_messages::generate_call_id;
use crate::stream_diagnostics::{OpenAiStreamDiagnostics, StreamTermination};
use crate::transport::{OpenAiTransport, ProviderTransport};
use crate::{LlmProvider, ProviderError};
use dream_engine_config::compat::ProviderCompat;

pub struct OpenAIProvider {
    inner: ComposedProvider,
}

impl OpenAIProvider {
    /// Attach headers sent with every upstream request (session metadata
    /// such as the enterprise `x-dream-conversation-id`). Generic transport
    /// capability — never overrides a provider-required header.
    pub fn with_extra_headers(mut self, extra_headers: reqwest::header::HeaderMap) -> Self {
        self.inner = self.inner.with_extra_headers(extra_headers);
        self
    }

    pub fn new(api_key: &str, base_url: &str, compat: ProviderCompat) -> Self {
        let transport = ProviderTransport::OpenAi(OpenAiTransport::new(api_key, base_url));
        let inner = ComposedProvider::new(transport, compat.clone());

        Self { inner }
    }
}

#[async_trait]
impl LlmProvider for OpenAIProvider {
    async fn stream(&self, request: &LlmRequest) -> Result<mpsc::Receiver<LlmEvent>, ProviderError> {
        self.inner.stream(request).await
    }
}

/// State for accumulating tool call deltas by index
struct ToolCallAccumulator {
    id: String,
    name: String,
    arguments: String,
    extra: Option<Value>,
}

pub(crate) struct StreamState {
    tool_calls: Vec<ToolCallAccumulator>,
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: u64,
    cache_creation_tokens: u64,
    diagnostics: OpenAiStreamDiagnostics,
    /// Deferred Done event: populated when finish_reason arrives, emitted on
    /// [DONE] so the final usage-only chunk has a chance to update token counts.
    pending_done: Option<LlmEvent>,
    /// Error payload carried inside a data frame of a 200-status stream
    /// (e.g. `data: {"error": ...}`); the stream processor fails the stream
    /// with it instead of letting the turn end as an empty success.
    stream_error: Option<ProviderError>,
}

impl StreamState {
    pub(crate) fn new() -> Self {
        Self {
            tool_calls: Vec::new(),
            input_tokens: 0,
            output_tokens: 0,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
            diagnostics: OpenAiStreamDiagnostics::default(),
            pending_done: None,
            stream_error: None,
        }
    }

    /// Take the provider error recorded from an in-stream error frame, if any.
    pub(crate) fn take_stream_error(&mut self) -> Option<ProviderError> {
        self.stream_error.take()
    }

    /// Emit the deferred Done event with up-to-date token counts.
    ///
    /// OpenAI sends usage in a separate trailing chunk (choices:[]) *after* the
    /// chunk that carries `finish_reason`. We defer the Done event until [DONE]
    /// so that token counts are always accurate.
    pub(crate) fn flush_done(&mut self) -> Option<LlmEvent> {
        let pending = self.pending_done.take()?;
        Some(match pending {
            LlmEvent::Done { stop_reason, .. } => LlmEvent::Done {
                stop_reason,
                usage: TokenUsage {
                    input_tokens: self.input_tokens,
                    output_tokens: self.output_tokens,
                    cache_creation_tokens: self.cache_creation_tokens,
                    cache_read_tokens: self.cache_read_tokens,
                },
            },
            other => other,
        })
    }

    /// Handle the `[DONE]` sentinel: flush accumulated tool calls that never
    /// got a finish_reason, then emit the deferred Done.
    ///
    /// Some OpenAI-compatible gateways close the stream with `[DONE]` without
    /// ever sending a finish_reason. Text deltas survive that (they are emitted
    /// as they arrive) but tool calls only leave the accumulator on a
    /// finish_reason, so they used to vanish silently. `[DONE]` is an explicit
    /// end-of-message signal, so the accumulated calls are complete. A bare EOF
    /// is deliberately not handled here: there the stream may have been cut
    /// mid-call and must fail so the runner can retry.
    pub(crate) fn finish_on_done_sentinel(&mut self, auto_tool_id: bool) -> Vec<LlmEvent> {
        let mut events = Vec::new();
        if self.pending_done.is_none() && !self.tool_calls.is_empty() {
            tracing::warn!(
                target: "dream_engine_providers",
                tool_call_count = self.tool_calls.len(),
                "stream ended with [DONE] but no finish_reason; emitting accumulated tool calls"
            );
            self.queue_tool_uses(&mut events, auto_tool_id);
        }
        events.extend(self.flush_done());
        events
    }

    /// Drain accumulated tool calls into `ToolUse` events and defer a
    /// `ToolUse` Done.
    fn queue_tool_uses(&mut self, events: &mut Vec<LlmEvent>, auto_tool_id: bool) {
        for tc in self.tool_calls.drain(..) {
            let id = if tc.id.is_empty() && auto_tool_id {
                generate_call_id()
            } else {
                tc.id
            };
            let input: Value = match serde_json::from_str(tc.arguments.trim()) {
                Ok(v) => v,
                Err(e) => {
                    // Do not silently swallow — an unparseable arguments
                    // string means the tool will receive empty params and fail
                    // with a confusing "missing field" error downstream.
                    tracing::warn!(
                        target: "dream_engine_providers",
                        tool_call_id = %id,
                        tool = %tc.name,
                        args_len = tc.arguments.len(),
                        error = %e,
                        "failed to parse tool_call arguments; falling back to empty object"
                    );
                    Value::Object(serde_json::Map::new())
                }
            };
            if tc.name.is_empty() {
                tracing::warn!(
                    target: "dream_engine_providers",
                    tool_call_id = %id,
                    "provider emitted tool_call with empty function name; recorded to history as-is"
                );
            }
            events.push(LlmEvent::ToolUse {
                id,
                name: tc.name,
                input,
                extra: tc.extra,
            });
        }
        self.pending_done = Some(LlmEvent::Done {
            stop_reason: StopReason::ToolUse,
            usage: TokenUsage::default(),
        });
    }

    fn get_or_create_tool(&mut self, index: usize) -> &mut ToolCallAccumulator {
        while self.tool_calls.len() <= index {
            self.tool_calls.push(ToolCallAccumulator {
                id: String::new(),
                name: String::new(),
                arguments: String::new(),
                extra: None,
            });
        }
        &mut self.tool_calls[index]
    }

    pub(crate) fn diagnostics_mut(&mut self) -> &mut OpenAiStreamDiagnostics {
        &mut self.diagnostics
    }

    pub(crate) fn emit_diagnostics(&self, termination: StreamTermination, duration: Duration) {
        self.diagnostics
            .emit_summary(termination, duration, self.input_tokens, self.output_tokens);
    }
}

/// Cache-write count of a chat-completions `usage` block, wherever the vendor
/// puts it: nested under `prompt_tokens_details` (OpenRouter, Moonshot,
/// DashScope, LiteLLM) or Anthropic-named at the top level (gateways fronting
/// Claude). `None` = the block does not report writes at all.
fn reported_cache_write(usage: &Value) -> Option<u64> {
    [
        "/prompt_tokens_details/cache_write_tokens",
        "/prompt_tokens_details/cache_creation_tokens",
        "/prompt_tokens_details/cache_creation_input_tokens",
        "/cache_creation_input_tokens",
        "/cache_write_tokens",
    ]
    .iter()
    .find_map(|path| usage.pointer(path).and_then(Value::as_u64))
}

/// Recovers `(cache_write, output)` from a `usage` block that counts cache
/// writes as completion tokens.
///
/// Observed on a LiteLLM gateway serving Claude over chat completions: the
/// first call of a conversation reports `prompt 9462, completion 9493, total
/// 9494`, and the next call reads exactly `9493 - (9494 - 9462) = 9461` tokens
/// from cache. `completion_tokens` is by definition part of the total, so
/// `completion > total - prompt` cannot be real output; the excess is the
/// write, and `total - prompt` is what the model actually produced.
///
/// Left alone when the excess does not fit in the uncached prompt, or equals
/// the cache read (a total that merely leaves cached tokens out).
fn cache_write_folded_into_completion(usage: &Value, cache_read: u64) -> Option<(u64, u64)> {
    let prompt = usage["prompt_tokens"].as_u64()?;
    let completion = usage["completion_tokens"].as_u64()?;
    let output = usage["total_tokens"].as_u64()?.checked_sub(prompt)?;
    let excess = completion.checked_sub(output)?;
    let fits = excess > 0 && excess != cache_read && excess <= prompt.saturating_sub(cache_read);
    fits.then_some((excess, output))
}

pub(crate) fn parse_sse_chunk(data: &str, state: &mut StreamState, auto_tool_id: bool) -> Vec<LlmEvent> {
    let mut events = Vec::new();

    let json: Value = match serde_json::from_str(data) {
        Ok(v) => v,
        Err(_) => {
            state.diagnostics.observe_invalid_json();
            return events;
        }
    };
    state.diagnostics.observe_json(&json);

    // Some gateways deliver terminal errors as a data frame in a 200-status
    // stream (`data: {"error": ...}`). Record the error so the stream
    // processor fails the stream instead of producing an empty outcome.
    if json.get("error").is_some_and(|error| !error.is_null()) {
        state.stream_error = Some(
            provider_error_from_json_body(&json, data.as_bytes()).unwrap_or_else(|| {
                ProviderError::Parse("Provider returned an error payload inside a successful stream".to_string())
            }),
        );
        return events;
    }

    // Extract usage if present
    if let Some(usage) = json.get("usage") {
        state.input_tokens = usage["prompt_tokens"].as_u64().unwrap_or(state.input_tokens);
        state.output_tokens = usage["completion_tokens"].as_u64().unwrap_or(state.output_tokens);
        state.cache_read_tokens = usage
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .or_else(|| usage["cached_tokens"].as_u64())
            .or_else(|| usage["prompt_cache_hit_tokens"].as_u64())
            .unwrap_or(state.cache_read_tokens);
        if let Some(written) = reported_cache_write(usage) {
            state.cache_creation_tokens = written;
        } else if let Some((written, output)) = cache_write_folded_into_completion(usage, state.cache_read_tokens) {
            state.cache_creation_tokens = written;
            state.output_tokens = output;
        }
    }

    let Some(choice) = json["choices"].as_array().and_then(|c| c.first()) else {
        return events;
    };

    let delta = &choice["delta"];

    // Reasoning content (OpenAI reasoning models). Some OpenAI-compatible
    // gateways stream it under `reasoning` instead of `reasoning_content`,
    // and some send an empty `reasoning_content` placeholder alongside the
    // real `reasoning` payload — an empty field must not shadow the other.
    if let Some(reasoning) = delta["reasoning_content"]
        .as_str()
        .filter(|text| !text.is_empty())
        .or_else(|| delta["reasoning"].as_str().filter(|text| !text.is_empty()))
    {
        events.push(LlmEvent::ThinkingDelta(reasoning.to_string()));
    }

    // Text content
    if let Some(content) = delta["content"].as_str()
        && !content.is_empty()
    {
        events.push(LlmEvent::TextDelta(content.to_string()));
    }

    // Tool calls
    if let Some(tool_calls) = delta["tool_calls"].as_array() {
        for tc in tool_calls {
            let index = tc["index"].as_u64().unwrap_or(0) as usize;
            let acc = state.get_or_create_tool(index);

            if let Some(id) = tc["id"].as_str() {
                acc.id = id.to_string();
            }
            // Only overwrite when non-empty — some third-party APIs send `"name":""`
            // in every delta chunk which would erase the real name from the first chunk.
            if let Some(name) = tc["function"]["name"].as_str().filter(|n| !n.is_empty()) {
                acc.name = name.to_string();
            }
            if let Some(args) = tc["function"]["arguments"].as_str() {
                // Some OpenAI-compatible gateways (observed on LiteLLM fronting
                // DeepSeek/Kimi reasoning models) emit a *complete* placeholder
                // object (e.g. "{}") in the first tool_call delta, then stream
                // the real arguments in subsequent deltas. Naively concatenating
                // yields invalid JSON like `{}{"skill":"..."}`, which later
                // fails to parse and gets silently downgraded to `{}` — so the
                // tool receives empty parameters and errors with "missing field".
                //
                // Detect this: if what we've accumulated so far is already a
                // complete, valid JSON value and the incoming fragment begins a
                // fresh object/array, the earlier content was a placeholder —
                // discard it and start over with the real arguments.
                if !acc.arguments.is_empty()
                    && (args.starts_with('{') || args.starts_with('['))
                    && serde_json::from_str::<Value>(acc.arguments.trim()).is_ok()
                {
                    acc.arguments.clear();
                }
                acc.arguments.push_str(args);
            }
            if let Some(extra) = tc.get("extra_content").filter(|v| !v.is_null()) {
                acc.extra = Some(extra.clone());
            }
        }
    }

    // Check finish_reason — defer Done until [DONE] so the trailing usage
    // chunk (choices:[]) can update token counts first.
    if let Some(finish_reason) = choice["finish_reason"].as_str() {
        match finish_reason {
            "length" => {
                // A tool call may still have been mid-stream when the output
                // limit hit: its accumulated `arguments` is an incomplete
                // JSON fragment that can never be completed or executed.
                // Surface it as a distinct truncation marker (not a real
                // ToolUse) instead of silently dropping it, so the agent
                // layer can tell the user what happened and retry with tools
                // still enabled.
                for tc in state.tool_calls.drain(..) {
                    let id = if tc.id.is_empty() && auto_tool_id {
                        generate_call_id()
                    } else {
                        tc.id
                    };
                    events.push(LlmEvent::ToolCallTruncated { id, name: tc.name });
                }
                state.pending_done = Some(LlmEvent::Done {
                    stop_reason: StopReason::MaxTokens,
                    usage: TokenUsage::default(),
                });
            }
            _ if !state.tool_calls.is_empty() => {
                // Emit accumulated tool calls whatever the finish_reason says.
                // Gemini uses "stop", legacy gateways use "function_call", and
                // some vendors use their own values; dropping the calls would
                // leave the turn looking like a text-only answer, so the agent
                // announces an action ("dispatching now") and never performs it.
                if !matches!(finish_reason, "tool_calls" | "stop") {
                    tracing::warn!(
                        target: "dream_engine_providers",
                        finish_reason,
                        tool_call_count = state.tool_calls.len(),
                        "non-standard finish_reason carried tool calls; treating as tool_calls"
                    );
                }
                state.queue_tool_uses(&mut events, auto_tool_id);
            }
            "stop" => {
                state.pending_done = Some(LlmEvent::Done {
                    stop_reason: StopReason::EndTurn,
                    usage: TokenUsage::default(),
                });
            }
            "tool_calls" => {
                // "tool_calls" with empty accumulator — shouldn't happen,
                // but treat as ToolUse for safety.
                state.pending_done = Some(LlmEvent::Done {
                    stop_reason: StopReason::ToolUse,
                    usage: TokenUsage::default(),
                });
            }
            _ => {}
        }
    }

    events
}

#[cfg(test)]
#[path = "openai_test.rs"]
mod openai_test;
