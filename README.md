# SVG Animation Generation via Diffusion Priors

Research on language-conditioned vector animation generation  

## Problem

Can we generate temporally coherent SVG animations directly from text prompts, using T2V diffusion priors and SDS loss — without relying on rasterization?

## Approach

```
Text Prompt
    ↓
T2V Diffusion Prior (SDS Loss)
    ↓
Differentiable Vector Renderer (DiffVG)
    ↓
SVG Animation (frame sequence of Bézier paths)
```

## Status

Literature review and problem formulation completed.  
Implementation was not pursued further within the lab period.

## Author

**Jiwoo Won** · [jiow2003@sookmyung.ac.kr](mailto:jiow2003@sookmyung.ac.kr) · [jiwoooda.github.io](https://jiwoooda.github.io)
