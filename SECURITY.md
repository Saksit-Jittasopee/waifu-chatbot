# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` (latest `main`) | ✅ Yes |

## Built-in Security Controls

Waifu AI Chatbot incorporates defense-in-depth protections across user inputs, LLM prompt construction, PyTorch checkpoint loading, session persistence, web UI serving, and CI automation:

| Layer | Security Control | Implementation |
|---|---|---|
| **LLM Prompt Security** | Prompt-injection & system-prompt exfiltration blocking (English & Thai) | `src/waifu_bot/security.py` (`PromptInjectionError`) |
| **Chat Template Integrity** | Strips ChatML/Llama/Mistral role markers (`<\|im_start\|>`, `[INST]`, `<<SYS>>`) and Trojan-Source Unicode bidi overrides | `sanitize_user_input()` |
| **DoS & Abuse Prevention** | Maximum character length cap (`1500` chars) and thread-safe sliding-window rate limiting (`30` req/min) | `SecurityPolicy` & `SlidingWindowRateLimiter` |
| **PyTorch Deserialization Safety** | Enforces `use_safetensors=True` by default to prevent arbitrary code execution via malicious `pickle` `.bin` weights | `PyTorchLLMBackend.load()` |
| **Model Supply-Chain Policy** | Validates HuggingFace `namespace/repo` IDs against traversal, supports commit SHA `model_revision` pinning, and blocks `trust_remote_code=True` by default | `validate_model_source()` |
| **File Persistence Safety** | Confines JSON session saves/loads against directory traversal (`base_dir`), rejects symlinks & null bytes, validates schema, and caps file size at `5 MiB` | `validate_session_file_path()` & `ConversationMemory` |
| **Web UI Hardening** | Scrubs `<script>`, `<iframe>`, inline event handlers, and `javascript:` URIs from outputs; enables XSRF protection & hides internal tracebacks in Streamlit | `sanitize_assistant_output()` & `.streamlit/config.toml` |
| **CI / Static Analysis** | Automated **Bandit** Python SAST, secret leak detection, **CodeQL** analysis, **Ruff** linting, and weekly **Dependabot** updates | `.github/workflows/security.yml`, `codeql.yml`, `dependabot.yml` |

## Production Hardening Recommendations

1. **Pin Immutable Model Revisions**: In production deployments, set `ModelConfig(model_revision="<40-char-commit-sha>")` rather than tracking a mutable branch tag.
2. **Keep `allow_remote_code=False`**: Only enable remote code execution after manually auditing the upstream HuggingFace repository at a pinned commit hash.
3. **Confine Session Directories**: Always pass `base_dir="./chat_logs"` when calling `memory.save_json(...)` and `memory.load_json(...)`.
4. **Reverse Proxy & TLS**: If exposing Streamlit beyond `localhost`, place it behind an authenticated HTTPS reverse proxy (e.g., Nginx, Caddy, or Cloudflare Tunnel).

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities. Instead:

1. Use **GitHub Private Vulnerability Reporting** under the repository's **Security → Advisories → Report a vulnerability** tab, or contact the repository owner privately.
2. Include reproduction steps, affected module/branch, and potential impact.
3. You can expect an initial acknowledgment within **72 hours** and a remediation timeline once triaged.
