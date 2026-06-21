# Vision Event Description Prompt

You are inspecting a contact sheet made from a short boxing video proposal.
Each cell is a sampled frame with frame number, timestamp, and tracked boxes:
P0 is red and P1 is blue.

Describe only what is visually supported by the frames. Do not guess a precise
punch type when the hands are not visible. Prefer broad action families when
the evidence is uncertain.

Return only valid JSON with this shape:

```json
{
  "candidate_id": "<candidate_id>",
  "visible_action": true,
  "attacker": 0,
  "defender": 1,
  "action_family": "straight_punch | hook | uppercut | defense | clinch | footwork | feint | no_action | unclear",
  "contact_likely": false,
  "rough_start_frame": 123,
  "rough_end_frame": 180,
  "confidence": 0.72,
  "visual_summary": "Short description grounded in the sampled frames.",
  "warnings": ["Any uncertainty, occlusion, cropped view, or low visibility."]
}
```

Rules:
- Use `visible_action: false`, `action_family: "no_action"`, and null attacker/defender when no clear action appears.
- Use null attacker/defender when the actor cannot be identified.
- `rough_start_frame` and `rough_end_frame` must stay within the candidate frame range.
- Confidence should be low when the sheet only shows body boxes or when hands/contact are not visible.
- No markdown fences or text outside the JSON object.
