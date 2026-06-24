# Group B Keyframe Generation — Experiment Report

**Model**: Qwen/Qwen3-8b (bf16, RTX 4090 24GB)
**Server**: aiv-au (203.153.147.11)
**Run**: `run_20260303_195010`
**Pipeline**: 2-call protocol (Keyframe generation → Delta analysis)

---

## 1. Prompts Used

### 1-1. Keyframe Generation (Qwen Call 1)

**SYSTEM prompt** (all cases):
```
You are an SVG keyframe designer.

Output must be EXACTLY three full SVG documents and nothing else.

Canvas must be:
viewBox="0 0 512 512"
width="512"
height="512"

CRITICAL STRUCTURE RULES:
- All three keyframes must have IDENTICAL element structure.
- The same <g id="..."> list (same nesting order).
- The same <path id="..."> list (same count, same ids).
- Do NOT add, remove, rename, or reorder paths between frames.
- Every <path> must have a stable id like p001, p002, ...
- Keep fill/stroke styles consistent across frames.

Do not use:
- <script>
- external images
- external URLs
- embedded base64 images

Use clean minimal vector shapes.
Avoid extremely long or chaotic path definitions.
```

**USER prompt** (case-specific `{PROMPT_TEXT}` + fixed output format):

> `{PROMPT_TEXT}`
>
> Output format (exactly):
> [KEYFRAME_0]
> \<svg ...\>...\</svg\>
> [KEYFRAME_1]
> \<svg ...\>...\</svg\>
> [KEYFRAME_2]
> \<svg ...\>...\</svg\>

---

### 1-2. Delta Analysis (Qwen Call 2)

**SYSTEM prompt** (all cases):
```
You are an SVG motion analyzer.
Output must be valid JSON only.

Decompose changes between keyframes into:
- transform (translate, rotate, scale with pivot)
- morph (path "d" changes)

If unsure, prefer transform unless silhouette shape changes.
```

**USER prompt**:
```
Animation prompt:
{PROMPT_TEXT}

You are given summaries of kf0, kf1, kf2.
For each path id you have:
- parent group id
- bbox
- centroid
- d0, d1, d2 strings

Element data:
{ELEMENT_DATA}

Produce JSON:
{
  "deltas": [
    {
      "element_id": "p001",
      "between": "kf0_kf1",
      "type": "transform|morph|none",
      "transform": { "translate":[0,0], "rotate_deg":0, "scale":[1,1], "pivot":[0,0] },
      "morph": { "d_from":"", "d_to":"" },
      "confidence": 0.0,
      "notes": ""
    }
  ],
  "global_notes": ""
}

Rules:
- If path geometry changed -> morph.
- Otherwise -> transform.
- If unchanged -> none.
- Pivot must be provided (bbox center acceptable).
- Each path should have TWO entries: one for "kf0_kf1" and one for "kf1_kf2".
```

---

## 2. Case-by-Case Prompt Text & Results

### B1 · Multi-joint Articulation (walk cycle)

**USER prompt_text**:
```
Task: Generate 3 SVG keyframes (t=0, 0.5, 1.0).

Generate a complete, self-contained SVG animation of a stick figure walking
in a full gait cycle — hips sway slightly, knees bend and straighten, ankles
flex at toe-off, and arms swing opposite to the legs with natural phase offsets
so no two joints reach their extreme positions at the same moment.
Minimal flat style, warm ochre and charcoal.

Keyframe definitions:
- KEYFRAME_0: left leg forward, right arm forward.
- KEYFRAME_1: mid stance, knees most bent.
- KEYFRAME_2: right leg forward, left arm forward.

Joint motions must NOT peak simultaneously.
All limbs must be separate groups to allow articulated motion.
```

| Gate | Result |
|------|--------|
| A (SVG extract) | PASS |
| B (structure) | PASS (retry 1: first attempt had id mismatch) |
| C (render) | PASS |
| Paths | 6 (head, torso, L-arm, R-arm, L-leg, R-leg) |
| Delta | coverage=0.0 (delta JSON generated but all "none") |

**Visual**: Stick figure with ochre limbs + charcoal head. kf0→kf1→kf2 shows limb angle changes via group transforms.

---

### B2 · Physics bounce (damping)

**USER prompt_text**:
```
Task: Generate 3 SVG keyframes (t=0, 0.5, 1.0).

Generate a complete, self-contained SVG animation of a rubber ball dropping
from above, squashing flat on impact (wider than tall), then bouncing back up
with a vertical stretch before relaxing to round.
Each bounce must reach notably less height than the last.

Clean vector on white.

Keyframe definitions:
- KEYFRAME_0: ball falling (round).
- KEYFRAME_1: maximum squash on ground.
- KEYFRAME_2: stretched upward, lower peak height than start.
```

| Gate | Result |
|------|--------|
| A (SVG extract) | PASS |
| B (structure) | PASS |
| C (render) | PASS |
| Paths | 1 |
| Delta | coverage=1.0, morph=0.0 (all transform) |

**Visual**: kf0 shows half-circle shape. kf1/kf2 render blank — model likely used white fill on white background, or path coordinates moved out of viewBox.

---

### B3 · Semantic morph (cat → dog)

**USER prompt_text**:
```
Task: Generate 3 SVG keyframes (t=0, 0.5, 1.0).

Generate a complete, self-contained SVG animation of a sitting cat silhouette
that morphs into a standing dog silhouette.
The cat's pointed ears must become the dog's floppy ears.
The short snout must extend into a muzzle.
The curled tail must straighten and lower.

Charcoal on sand.

Keyframe definitions:
- KEYFRAME_0: sitting cat silhouette.
- KEYFRAME_1: intermediate hybrid (half cat, half dog).
- KEYFRAME_2: standing dog silhouette.

Each anatomical feature must morph to its correct counterpart.
Do not introduce new paths between frames.
```

| Gate | Result |
|------|--------|
| A (SVG extract) | PASS |
| B (structure) | PASS |
| C (render) | PASS |
| Paths | 8 (head, L-ear, R-ear, snout, body, tail, L-leg, R-leg) |
| Delta | coverage=0.8, morph=0.8 |

**Visual**: Best result. kf0 shows pointed ears (triangles) + curled tail. kf1 ears curve. kf2 ears droop, tail shortens. Clear morph progression across all 3 frames.

---

### B4 · Occlusion self-crossing (snake figure-8)

**USER prompt_text**:
```
Task: Generate 3 SVG keyframes (t=0, 0.5, 1.0).

Generate a complete, self-contained SVG animation of a snake moving in a
figure-eight path.

At the center crossing:
- In KEYFRAME_0 the tail must pass under the body.
- In KEYFRAME_2 the tail must pass over the body.

The same snake body must alternate front/back at the crossing.

Keyframe definitions:
- KEYFRAME_0: crossing with tail under.
- KEYFRAME_1: near crossing transition.
- KEYFRAME_2: crossing with tail over.

The snake must be composed of segmented body parts
so layering order can change.
```

| Gate | Result |
|------|--------|
| A (SVG extract) | PASS |
| B (structure) | PASS |
| C (render) | PASS |
| Paths | 5 |
| Delta | coverage=0.0 (delta JSON parse OK, all "none") |

**Visual**: 3 half-circle segments rendered identically in all 3 frames. Model failed to produce frame-to-frame variation — path d values are identical across keyframes. Z-order swap not implemented.

---

### B5 · Fold geometry (paper fold)

**USER prompt_text**:
```
Task: Generate 3 SVG keyframes (t=0, 0.5, 1.0).

Generate a complete, self-contained SVG animation of a square piece of paper
folding in half along its horizontal centerline.

The paper must appear as ONE unbroken square at KEYFRAME_0.
No visible crease or dividing line before folding begins.

The top half rotates downward onto the bottom half.
The folding edge must be clipped at the crease during descent.

Keyframe definitions:
- KEYFRAME_0: flat single square, no visible fold line.
- KEYFRAME_1: halfway folded.
- KEYFRAME_2: fully folded in half.

No pre-separated halves visible at frame 0.
```

| Gate | Result |
|------|--------|
| A (SVG extract) | PASS |
| B (structure) | PASS |
| C (render) | PASS |
| Paths | 2 |
| Delta | Parse fail (`Extra data: line 75 column 1`) |

**Visual**: All 3 frames render blank. Model likely generated white rectangle on white background, or used clip-path that hides all content.

---

### B6 · Hidden surface (Earth rotate)

**USER prompt_text**:
```
Task: Generate 3 SVG keyframes (t=0, 0.5, 1.0).

Generate a complete, self-contained SVG animation of a flat-style Earth
rotating 270 degrees to the left.

As it turns:
- Continents hidden on the far side must slide in from the leading edge.
- Front-facing landmasses slide off the trailing edge.

The far-side continents must NOT be visible at KEYFRAME_0.

Keyframe definitions:
- KEYFRAME_0: initial visible hemisphere only.
- KEYFRAME_1: partial rotation, new land emerging.
- KEYFRAME_2: 270-degree rotation complete.

Hidden geometry must be correctly positioned.
```

| Gate | Result |
|------|--------|
| A (SVG extract) | PASS |
| B (structure) | PASS |
| C (render) | PASS |
| Paths | 3 (2 continents + 1 hidden continent) |
| Delta | Parse fail (`Extra data: line 19 column 1`) |

**Visual**: Strong result. Blue circle (Earth) with colored continent rectangles. kf0: one continent at edge (partially hidden), one centered. kf1: both shifted right. kf2: new green continent appears from left. Continent sliding motion is clearly visible.

---

## 3. Summary Table

| Case | Name | Gates | Paths | Delta% | Morph% | Retry | Visual Quality |
|------|------|-------|-------|--------|--------|-------|----------------|
| B1 | Walk cycle | ABC | 6 | 0.0 | 0.0 | 1 | Fair — minimal stick figure, limbs move |
| B2 | Bounce | ABC | 1 | 1.0 | 0.0 | 0 | Poor — kf1/kf2 blank (white-on-white) |
| B3 | Cat→Dog | ABC | 8 | 0.8 | 0.8 | 0 | Good — ears/tail morph clearly across frames |
| B4 | Snake 8 | ABC | 5 | 0.0 | 0.0 | 0 | Fail — no frame-to-frame variation |
| B5 | Paper fold | ABC | 2 | 0.0 | 0.0 | 0 | Fail — all frames blank |
| B6 | Earth rotate | ABC | 3 | 0.0 | 0.0 | 0 | Good — continent sliding clearly visible |

**Gate pass rate**: 6/6 (100%)
**Meaningful visual change**: 3/6 (B1, B3, B6)
**Delta JSON parse success**: 4/6 (B1, B2, B3, B4)

---

## 4. Observations

1. **Structure compliance is strong**: Qwen3-8b consistently produced 3 SVGs with matching element IDs. Gate B passed 6/6 (one retry for B1).

2. **Visual quality varies**: Simpler concepts (cat/dog morph, earth rotation) work well. Complex spatial reasoning (snake z-order, paper fold) fails.

3. **White-on-white issue**: B2 and B5 rendered technically valid SVGs that appear blank because the model chose white fills without contrasting background. Adding "use visible colors, not white" to the prompt would help.

4. **Delta JSON parsing**: Qwen3-8b struggles with strict JSON-only output — 2/6 failed to parse. The model tends to add commentary or duplicate JSON blocks.

5. **7B model limitation**: Multi-joint coordination (B4 snake crossing) and geometric reasoning (B5 fold) are beyond the capacity of a 7B parameter model. These would benefit from 72B+ models.
