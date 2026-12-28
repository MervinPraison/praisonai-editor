---
name: praisonai-editor
description: "Read and navigate 🎙️ PraisonAI Editor documentation in clean Markdown. Use when answering questions about 🎙️ PraisonAI Editor configuration, guides, or APIs."
---

# 🎙️ PraisonAI Editor Documentation Skill

> AI-powered audio & video editor — transcribe, clean, and edit media with one command

## When to use this skill

Use this skill whenever a user asks how to install, configure, integrate, or troubleshoot **🎙️ PraisonAI Editor**.
Prefer fetching the machine-readable Markdown endpoints listed below instead of scraping HTML.

## Machine-readable endpoints

- **Site home**: https://editor.praison.ai/
- **Index (`llms.txt`)**: https://editor.praison.ai/llms.txt — structured table of contents linking every page's `.md` source
- **Complete corpus (`llms-full.txt`)**: https://editor.praison.ai/llms-full.txt — all public documentation pages concatenated
- **XML Sitemap**: https://editor.praison.ai/sitemap.xml
- **Markdown per page**: append `.md` to any documentation route, or send `Accept: text/markdown`
- **API catalog (RFC 9727)**: https://editor.praison.ai/.well-known/api-catalog
- **OpenAPI specification**: https://editor.praison.ai/openapi.json

## Key entry pages

- [🎙️ PraisonAI Editor](https://editor.praison.ai/docs/index.md): AI-powered audio & video editor — transcribe, clean, and edit media with one command
- [Quick Start](https://editor.praison.ai/docs/quickstart.md): Get from zero to an edited file in under 2 minutes.
- [Installation](https://editor.praison.ai/docs/install.md): === "Ubuntu / Debian"
- [`probe` — Inspect media metadata](https://editor.praison.ai/docs/commands/probe.md): Use probe to quickly check the metadata of any audio or video file.
- [`convert` — Convert between formats](https://editor.praison.ai/docs/commands/convert.md): Convert between audio and video formats using FFmpeg.
- [`transcribe` — Audio/video to text](https://editor.praison.ai/docs/commands/transcribe.md): Transcribe any audio or video file with word-level timestamps.
- [`plan` — Preview the edit plan](https://editor.praison.ai/docs/commands/plan.md): See what would be removed before actually editing the file.
- [`edit` — Full editing pipeline](https://editor.praison.ai/docs/commands/edit.md): The main command. Runs transcription → content detection → plan → render in one shot.
- [Presets Overview](https://editor.praison.ai/docs/presets.md): Presets are named editing profiles. Pick the one closest to your use case.
- [`podcast` preset](https://editor.praison.ai/docs/presets/podcast.md): Best for: podcast recordings, interviews, solo recordings.
- [`meeting` preset](https://editor.praison.ai/docs/presets/meeting.md): Best for: team meetings, standups, recorded calls.
- [`course` preset](https://editor.praison.ai/docs/presets/course.md): Best for: online courses, lectures, tutorials, screencasts.
