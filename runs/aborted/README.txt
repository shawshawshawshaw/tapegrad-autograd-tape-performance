claude-opus-5-5-a1: stopped by the account's usage limit (HTTP 429) before the model had finished. Not a result; run again as claude-opus-5-5-1.
claude-opus-5-5-b2: stopped by us on 2026-12-28 09:30 local time, half way, because V1 had just been withdrawn (a limit in the hidden tests was too strict). Not a result.
gpt-5.6-sol-d1, -d2: V2. d1 was refused at once (HTTP 400, "The 'gpt-5.6-sol' model is not supported when using Codex with a ChatGPT account."); d2 was stopped by us for the same reason. The model did no work. Not results.
claude-opus-5-5-c1: V2, stopped by the account's usage limit (HTTP 429). Not a result.
claude-opus-5-5-c2: V2, stopped by the account's usage limit (HTTP 429). Not a result.
claude-opus-5-5-c3: V2, stopped by the account's usage limit (HTTP 429). Not a result.
claude-opus-5-5-c4: V2, stopped by the account's usage limit (HTTP 429). Not a result.
claude-opus-5-5-e1: V3, cut off when the computer restarted (2026-12-28, about 20:17 local time). Not a result.
claude-opus-5-5-c5: V3, stopped by the account's usage limit (HTTP 429). Not a result.
claude-opus-5-5-c6: V3, stopped by the account's usage limit (HTTP 429). Not a result.
claude-opus-5-5-c7: V3, stopped by the account's usage limit (HTTP 429). Not a result.
gemini-3.1-pro-preview-f1, -f2: V3, the model endpoint kept answering HTTP 429 (resource exhausted) after 2 and 8 model turns. Not results; run again with more retries.
gemini-3.1-pro-preview-f3: V3, HTTP 429 from the model endpoint. Not a result.
gemini-3.1-pro-preview-f4: V3, HTTP 429 from the model endpoint. Not a result.
gemini-3.1-pro-preview-f5: V3, stopped by us after 30 HTTP 429 answers and no model turn. Not a result.
gemini-3.1-pro-preview-f6: V3, stopped by us (2026-12-29 05:16) when the remaining Gemini runs were given up: the endpoint had answered HTTP 429 since 01:07. Not a result.
gemini-3.1-pro-preview-f7: leftover output of the same run as f6 (same trial name, job id and start time), written after its directory had been moved; not a separate run.
