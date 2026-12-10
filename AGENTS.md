# Repository instructions

<!-- SEMBLE_START -->
## Semble Code Search

Always call `mcp__semble__search` before using Grep, Glob, or Read to explore the codebase. Pass this repository's root as `repo` and use `content: "docs"` for documentation, `"config"` for configuration, or `"all"` for everything.

Navigate directly to returned paths and lines. Inspect full files only when the returned chunk lacks enough context. Use `mcp__semble__find_related` to discover related implementations. Use Grep/Glob/Read for exact path lookup, exhaustive literal matches, or additional context missing from the search results.

CLI fallback:

```bash
semble search "query" . --content all
semble find-related path/to/file 42 .
```

If `semble` is unavailable, use `uvx --from "semble[mcp]" semble`.
<!-- SEMBLE_END -->

## Visualizations in every future article

The author wants explanatory visuals like those in **How Long Can AI Agents Work Without Human Intervention?** in every future article. Include them as part of writing the article, without waiting for a separate request.

- Include at least one substantive visualization in every new article. Longer articles should normally have two to four, placed next to the arguments they explain. Prefer useful explanation over decorative repetition.
- Build visuals with **native HTML and CSS**, rendered directly in the article through Hugo shortcodes. They should remain sharp, selectable, accessible and responsive. Do not replace these diagrams with screenshots, AI-generated images, or rasterized text.
- Choose the visual form to fit the subject: proportional bar charts for quantities, connected steps for processes and failure paths, before/after workflows for comparisons, or segmented tasks with verification checkpoints. Do not copy a diagram's claims into an unrelated article just to reuse its layout.
- Use concise titles, readable labels, clear direction and meaningful grouping. The visual should explain something that would otherwise take more effort to understand in prose.

### Reference implementation and style

Read these existing files before implementing article visuals:

- `content/posts/how-long-can-ai-agents-work-without-human-intervention.md`
- `layouts/shortcodes/agent-autonomy.html`
- `static/css/agent-autonomy.css`
- `layouts/partials/header.html` for conditional stylesheet loading

The existing shortcode supports these diagrams:

```go-html-template
{{< agent-autonomy "horizon" >}}
{{< agent-autonomy "checkpoints" >}}
{{< agent-autonomy "context" >}}
{{< agent-autonomy "workflow" >}}
```

Reuse these only when their content fits. For a different subject, create or extend a semantic shortcode with appropriate content instead of changing the meaning of an existing published diagram. Preserve existing shortcode behavior.

- Follow the established appearance: dark charcoal panels, restrained rounded corners, the blog's existing fonts, high-contrast text, teal for verified paths or progress, amber for caution, and red for risk or failure. Use the reference CSS tokens rather than introducing an unrelated design system.
- Use real text and CSS layout for nodes, connectors, bars and labels. JavaScript is unnecessary for static explanations; add interaction only when it materially helps readers explore the idea.
- Scope styles to the visualization component and load its CSS only on pages that use it. Account for the article's existing list and typography rules so diagrams do not inherit unwanted indentation or spacing.

### Accuracy, accessibility and verification

- Keep measured results, worked examples and hypothetical projections clearly distinct. Put assumptions and qualifications within the visual where needed. Never present an illustrative projection as a forecast or an example as research evidence.
- Verify calculations, units, bar proportions, ordering and labels. Use a shared scale for bars being compared, and state when duration means human-equivalent work rather than agent runtime.
- Use semantic figures with unique accessible labels and ordered lists for sequential processes. Keep meaningful information available as text; hide decorative connectors from assistive technology where applicable. Do not communicate meaning through color alone.
- Make workflows stack and labels wrap on narrow screens. Avoid fixed heights, clipped text and page-level horizontal scrolling. Keep diagrams readable at 320px and 390px, on tablet and desktop, and at increased text zoom. Provide a legible print treatment.
- Build with Hugo and inspect the actual rendered article at `http://localhost:41445/` when that preview server is available. Check each diagram in a real browser at desktop and mobile sizes, including narrow-screen overflow and stylesheet loading. Do not rely only on source inspection.
- When publication is requested, verify the deployed article includes the visualizations and that their CSS loads successfully before reporting completion.
