# Serving Models

[README](../README.md) | [Client setup](CLIENTS.md)

## Start locally

```sh
./ds4-server --ctx 32768
```

The default address is `http://127.0.0.1:8000`. Use `--host 0.0.0.0` to listen
on other interfaces. Restrict access to trusted clients; for an Internet-facing
deployment, put authentication and TLS in front of the server.

`--cors` enables browser cross-origin headers. It does not change the listening
address or provide access control.

The selected build chooses the backend. Pass `-m FILE` for an explicit model.
Use `--chdir /path/to/ds4` when starting outside the project directory so
relative runtime files such as Metal kernels can be found.

## APIs

| Endpoint | Use |
| --- | --- |
| `GET /v1/models` | Loaded model information |
| `POST /v1/chat/completions` | OpenAI-style chat |
| `POST /v1/responses` | Responses-style requests and continuations |
| `POST /v1/completions` | Text completions |
| `POST /v1/messages` | Anthropic-style messages |

The Flash and PRO names accepted by the model endpoints are compatibility
aliases, not separate loaded models. The GGUF passed at startup selects the model.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Explain Redis streams."}],"stream":true}'
```

Chat, Responses, and Anthropic support tools and SSE streaming. Reasoning is
returned separately from visible text in each API's native form. Standard
sampling and output-budget fields are supported; explicit request parameters
take precedence over defaults.

The default sampling settings are temperature 1, top-p 1, and min-p 0.05.
For DeepSeek, thinking is on by default. `reasoning_effort=max` selects Think
Max only with sufficient context; otherwise it falls back to normal thinking.
`xhigh` maps to normal thinking, not Think Max. Use `think:false`, a disabled
thinking object, or a non-thinking model alias for direct answers.

### Structured output

`/v1/chat/completions` honours `response_format`. Type `text` leaves the reply
free, `json_object` asks for any JSON object, and `json_schema` asks for JSON
matching `json_schema.schema`. Any other type is rejected with a 400. Responses
and Anthropic requests do not take it.

The reply is held to the schema during sampling: a token that would break it
is refused and another is drawn, so the reply always parses and validates, and
the turn ends as soon as the JSON value closes. The schema is also given to the
model in a system message. With thinking on, the reasoning is free and the
constraint starts after it. When the request also has tools, the model may
still answer with a tool call instead.

Enforced keywords: `type`, `properties`, `required`, `additionalProperties`,
`items`, `enum`, `const`, `anyOf`, `oneOf` (treated as `anyOf`), `allOf` with a
single branch, and local `$ref`. An object that lists properties accepts only
those unless `additionalProperties` says otherwise. Lengths, ranges, `pattern`
and `format` are not enforced. `max_tokens` can still cut a reply short, with
`finish_reason` `"length"`.

These requests decode one sampled token at a time, without chain decode or
DFlash: about 40.2 t/s against 41.5 t/s for a plain request at short context
on an M3 Ultra.

GLM tool-call arguments are typed by the tool's schema, so arrays, objects,
numbers and booleans come back as JSON values rather than strings.

### Tool choice

For GLM, `/v1/chat/completions` enforces `tool_choice`. `"auto"` leaves the
choice to the model and `"none"` turns tools off. `"required"` makes the reply
a call to one of the declared tools, and
`{"type":"function","function":{"name":"X"}}` makes it a call to `X`. After any
reasoning, the reply is held to optional whitespace, `<tool_call>` and an
allowed tool name. The arguments are left to the model; they are not held to
the tool's schema. No instruction is added to the prompt. A forced call wins
over `response_format`. `"required"` or a named function without tools, a
name that is not among the tools, and a function object without a name are
rejected with a 400. Other values are treated as `"auto"`. For DeepSeek,
`tool_choice` other than `"none"` is not enforced.

A GLM turn ends after its first complete tool call, so a reply carries at most
one call; `parallel_tool_calls: false` is always met.

## Multiple sessions

```sh
./ds4-server --ctx 4096 --batched-session 4
```

Without `--batched-session`, there is one resident session. With it, the server
preallocates independent KV states and queues requests when all slots are busy.
Choose context and slot count together: a context that fits once may not fit
four times. Idle slots can be cached before reuse; active requests are not evicted.

| Backend/model | Decode execution |
| --- | --- |
| Metal, resident Flash | Native shared-expert/QKV batching where supported |
| Metal, GLM 5.2 | Ordered fallback |
| Metal, GLM 5.3 | Native batching through 2051 visible tokens; ordered fallback afterward |
| CUDA, supported multi-GPU Flash TP layout | Native grouped decode and mixed prefill/decode |
| Single-GPU CUDA, including Spark | Ordered fallback |

Fallback executes the rows separately. It provides concurrency and scheduling
fairness, not the aggregate speedup of native batching. Native grouping may
change floating-point reduction order slightly.

Long prefills yield to active decoders in bounded intervals, normally 128
tokens. `--mixed-prefill-quantum N` changes that interval for testing.
Session-batched serving uses ordinary target decoding, not MTP/DSpark.
For the eight-L40S example, see [CUDA GPUs](CUDA_MULTI_GPU.md#serve-multiple-users).

## Images

Start with the matching language GGUF and `--vision FILE`; see
[model-specific instructions](MODELS.md#vision).

OpenAI chat and Responses accept inline PNG/JPEG data URIs. Anthropic accepts
base64 image sources. Remote URLs and server-side file paths are rejected.
Image blocks preserve their order in the request, including image blocks nested
in an Anthropic `tool_result` content array (a read-file tool returning a PNG or
JPEG), which are rendered inside that tool result. The limit is 16 images and
a 64 MiB HTTP body. GLM-5.3 budgets at most 8,000 image tokens per image, so a
24 MP photo is resized to about 2874×2156 before encoding.

## Disk KV cache

Disk caching saves useful prefixes across slot reuse and server restarts:

```sh
./ds4-server --ctx 100000 \
  --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192
```

Clients can resend complete conversation histories. The server first tries
the live token prefix, then compatible rendered-text prefixes from disk, and
prefills the new suffix. With multiple slots, each slot has its own live state;
disk is the additional persistence layer, not the only way to retain sessions.

On GLM-5.3 the server also keeps, in memory, a snapshot of the model's
recurrent state at the end of each prompt. Resending the same prompt or
regenerating the reply reuses the whole prompt, also after a reply that was
cut off while still reasoning. A request that keeps the whole previous prompt
but changes what followed it, such as an agent loop that drops the reasoning
before appending the tool result, restores the snapshot and prefills only the
new tokens. None of this needs a disk cache.
The snapshot costs about 146 MiB per session regardless of context length, so
`--batched-session N` costs N times that. Editing an earlier message, inside
the previous prompt, is still a full prefill unless the disk KV cache holds a
checkpoint before the edit. Tensor-parallel and pipeline servers do not take
the snapshot.

TP cache loading rebuilds the saved token prefix on both ranks. It is not an
instantaneous restoration of both GPUs. Pipeline loading redistributes the
saved layer state over its route.

Defaults are intended to avoid saving fragile token boundaries. For unusual
workloads, the controls are `--kv-cache-min-tokens`,
`--kv-cache-cold-max-tokens`, `--kv-cache-continued-interval-tokens`,
`--kv-cache-boundary-trim-tokens`, and `--kv-cache-boundary-align-tokens`.
Check `./ds4-server --help` for their defaults.

Quantization variants may share compatible prefixes. Add
`--kv-cache-reject-different-quant` for same-quant reuse only.
Cache files contain prompt text and model state: treat the directory as
private. It is disposable; stop the server before clearing it.

## Tool history and debugging

For DeepSeek, the server preserves sampled DSML tool blocks and assigns
unguessable tool IDs. Replaying those IDs avoids retokenizing a differently
formatted JSON history. The bounded replay map can be stored in cache files.
When exact replay is unavailable, canonical rendering may require rebuilding
part of the prefix.

`--tool-memory-max-ids` bounds this map.
`--disable-exact-dsml-tool-replay` disables it for diagnostic comparisons.
Use `--trace /tmp/ds4-trace.txt` to record prompt rendering, cache decisions,
generated text, and tool-parser events. Traces can contain sensitive content.

Cache formats are implementation details. The current header and extension
definitions are in [ds4_kvstore.h](../ds4_kvstore.h) and
[ds4_kvstore.c](../ds4_kvstore.c); model-specific payload handling is in
[ds4.c](../ds4.c).
