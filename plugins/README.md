# Open Plugin & Preset Ecosystem

Drop new adapters or presets into these folders without modifying core pipeline logic:

- `plugins/ai/`: Multi-AI LLM adapters (`router.py`: Gemini -> Groq -> OpenRouter Free -> Ollama local).
- `plugins/assets/`: Stock video/image & vector icon adapters (`stock_router.py`: Pexels, Pixabay, Openverse CC0/CC-BY, Iconify SVG, optional Cloudflare Workers AI).
- `plugins/publishers/`: Publisher adapter registry (`registry.py`: Telegram, Instagram Reels, Threads, TikTok, plus Open Webhook `PUBLISH_WEBHOOK_URL`).
- `presets/archetypes/*.json`: Open Creative Direction archetype specs (`clean_editorial_minimal`, `kinetic_ugc_hybrid`, `documentary_calm`, `product_spec_commercial`, `split_screen_proof`, etc.).
- `templates/motion/*.html`: HyperFrames HTML/GSAP sub-compositions parametrized via `data-variable-values`.
