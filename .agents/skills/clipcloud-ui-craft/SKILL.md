---
name: clipcloud-ui-craft
description: Visual design system, AMOLED 3-layer studio aesthetics, live 9:16 preview, micro-interactions, and progressive disclosure layout rules for ClipCloud Studio (Telegram Mini App & Omalauncher). Use whenever designing, styling, or upgrading any screen, card, chip, preview, or modal in ClipCloud Studio.
---

# ClipCloud UI Craft Design System (v3.5)

## 1. Visual Identity & AMOLED 3-Layer Tokens
Never use flat `#000000` backgrounds with harsh solid borders. Always layer 3 surfaces with hairline borders and top-edge inner highlights:

```css
:root {
  --bg-canvas: #070a12;
  --bg-card: #111726;
  --bg-elevated: #192234;
  --border-hairline: rgba(255, 255, 255, 0.08);
  --border-active: rgba(56, 189, 248, 0.55);
  --inner-glow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
  --text-primary: #f8fafc;
  --text-secondary: #94a3b8;
  --text-muted: #64748b;
  --accent: #0ea5e9;
  --success: #10b981;
  --danger: #ef4444;
  --radius-card: 14px;
  --radius-chip: 10px;
}
```

### Dynamic Mode Aura Mapping
Update `--accent` and top ambient radial glow (`opacity: 0.14`) whenever `ai_mode` changes:
- `viral`: `#f59e0b` (Amber Gold)
- `edukasi`: `#0ea5e9` (Sky Cyan)
- `lucu`: `#eab308` (Warm Yellow)
- `podcast`: `#14b8a6` (Studio Teal)
- `sinematik`: `#8b5cf6` (Cinema Violet)

## 2. Progressive Disclosure & Visual Selectors
- Keep above-the-fold focused on:
  1. Compact Header + API Health Pill
  2. Horizontal Snap-Scroll 1-Tap Gradient Recipe Cards
  3. Smart URL/Brief Input Card
  4. Core Mode/Engine Switcher + Live 9:16 Mini-Preview
  5. Collapsible Studio Tuning Drawer
- Visual Selectors Over Plain Text:
  - `framing` options MUST include minimalist inline SVG aspect wireframes (`Single 9:16`, `Split 50:50`, `Blur Fit`).
  - `subtitle_style` options MUST render live typography samples (`"PILIH AMAN"`) using the preset's real weight, casing, and highlight color.
- Enforce `tabular-nums` for percentages/timers and minimum `42px` thumb tap targets.

## 3. Native Telegram Motion & Polish
- Apply spring tap scale (`:active { transform: scale(0.97); }`, `200ms cubic-bezier(0.22, 1, 0.36, 1)`).
- Use a sliding pill indicator for the 4-tab bar (`Buat | Preset | Hasil | Setup`) and shimmer skeleton loaders while fetching `GET /api/runs`.
- Trigger `Telegram.WebApp.HapticFeedback.selectionChanged()` on chip taps, bind primary submit to sticky `Telegram.WebApp.MainButton`, and bind modal dismissal to `Telegram.WebApp.BackButton`.

## 4. Forbidden Anti-Patterns
- Monotonous flat gray chip walls without visual hierarchy or grouping.
- Placing primary Generate CTA at the bottom of a long scroll instead of `MainButton`.
- Mixing more than 2 accent colors on a single screen or dropping body contrast below `4.5:1`.
