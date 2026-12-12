# Security & Data Provenance Policy

## Reporting a Vulnerability

If you discover a security issue, credential exposure, or provenance/licensing defect in **LibreMemo** (`Arvedo/librememo` or the public `arvedo/*` Hugging Face repositories), please report it privately before public disclosure:

- **Email:** `arved_oberstrass@cdemy.de` (cdemy GmbH)
- **GitHub:** Open a private Security Advisory on [`Arvedo/librememo`](https://github.com/Arvedo/librememo/security/advisories)

---

## Contributor & Runtime Security Guidelines

- **Never commit tokens or API keys:** Always pass `HF_TOKEN` and `OPENROUTER_API_KEY` via environment variables or Colab Secrets — never hardcode tokens or commit `.env` files.
- **Least-privilege Hugging Face tokens:** Community workers (`librememo-contribute`, `librememo-enrich`) only require a Hugging Face **Write** token to open community Pull Requests on `refs/pr/*`; they never need organization admin privileges.
- **Data provenance & license compliance:**
  - Wave-8B enrichment enforces a strict client-side and server-side allowlist (`Apache-2.0` `Qwen4-35B-A3B`, `MIT` `DeepSeek-V4.1-Flash`) and automatically sets `enforce_distillable_text: true` on OpenRouter requests.
  - All `arvedo/nate-base-v3` and `arvedo/librememo-v2-training-data` contributions must come strictly from commercially permissive, redistributable open sources (no closed-source API outputs, no `NC`/`SA`/`GPL` restrictions, no PII/private credentials).
