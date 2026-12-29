# VeriLens AI: frontend rules

## Product
Deepfake forensics SaaS for images, video and audio. Users are journalists,
investigators, trust-and-safety teams and developers. The product must feel
calm, precise and trustworthy, not like an AI demo.

## Scope
- Work on the React 19 + TypeScript app, not the Gradio Space.
- Do not change ML logic or existing API contracts.
- If a screen needs data with no endpoint, list it and ask me.

## Honesty (never break)
- No fake testimonials, customer logos, user counts, accuracy percentages,
  certifications or uptime claims.
- No hard-coded or mock data in shipped screens. Use empty states.
- A verdict is an estimate, never proof. Say so next to every result.
- Plans are sandbox plans. No fake payment forms.

## Color tokens (light / dark)
bg        #F3F5F7 / #0F141A
surface   #FFFFFF / #171E26
border    #D9DFE5 / #2A343F
text      #16202A / #E8EDF2
muted     #566573 / #9AA8B6
accent    #2447D8 / #7C93FF
fake      #C0262D / #FF7B80
real      #17734A / #4FC08D
uncertain #9A5B00 / #E5A84B
stage     #10151B (media viewer, both themes)
Verdict colors are only for results. Define all tokens in one CSS file.

## Type and spacing
- IBM Plex Sans. IBM Plex Mono only for code, hashes and API keys.
- Sizes: 14 table, 15 app body, 17 marketing body, 20, 28, 44 hero.
- 8px spacing grid. Radius 6px. Borders before shadows.
- Sentence case everywhere. Icons: lucide-react only.

## Do not use
Gradients, glow, glassmorphism, cards inside cards, rows of identical feature
cards, all-caps eyebrow labels, emoji as icons, scroll fade-in animations.

## Quality bar
- Check 1440px, 768px and 390px with the browser agent.
- Keyboard usable, visible focus, WCAG AA, never color alone.
- Every data screen has loading, empty and error states.
- Type check and build must pass before you say a task is done.
