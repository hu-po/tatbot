/** Lightweight conversational intent router for the Chat-First Inkmap Studio.
 *
 *  Turns natural user messages into concrete actions (create, edit, move, preview_skin, decompose)
 *  while delegating all body-surface grounding to InkLang and `config/body-site-setup-index.json`. */

export type StudioAction =
  | { kind: "preview_skin" }
  | { kind: "decompose" }
  | { kind: "list_poses"; filter?: string }
  | { kind: "set_pose"; poseQuery: string }
  | { kind: "move"; placementText: string }
  | { kind: "edit"; instruction: string }
  | { kind: "create"; subject: string; placementText: string };

const PREVIEW_RE = /\b(skin preview|preview on skin|look(s)? on (my )?(skin|arm|forearm|leg|body|shoulder|chest|back)|photoreal|realistic preview|see it on)\b/i;
const DECOMPOSE_RE = /\b(ink layers?|robot layers?|layer split|split (the )?layers?|decompose|ink plates?|stencil plates?)\b/i;
const LIST_POSES_RE = /^(?:list|show|what|pick|choose|change|see|view)?\s*(?:the\s+)?(?:all\s+)?(?:atlas\s+|studio\s+|body\s+|human\s+)?poses?(?:\s+(?:for|on)\s+(.+))?$/i;
const SET_POSE_RE = /^(?:(?:set|use|switch|change)\s+(?:the\s+)?(?:body\s+|human\s+)?pose\s*(?:to\s+)?|pose\s*[:\-]?\s+|switch\s+to\s+(?:the\s+)?(?=[a-z-]+(?:\s+pose)?$))(.+)$/i;
const DIRECT_POSTURE_RE = /^(?:lie|lay|sit|sitting|recline|reclined|supine|prone|side[\s-]lying)\b.*/i;
const MOVE_LEAD_RE = /^(move|put|place|shift|reposition|try)\s+(it|this|that|the tattoo|the design)?\s*(to|on|onto|at|above|below|near|under)\b/i;
const PURE_PLACEMENT_RE = /^(on|to|at|above|below|under|near)\s+(my|the|left|right|inner|outer|upper|lower)\b/i;
const EDIT_LEAD_RE = /^(make it|make the|swap|replace|change|turn|remove|delete|add|simplify|recolour|recolor|invert|tweak|edit|more|less|bigger|smaller|bolder|thinner)\b/i;
const PLACEMENT_SPLIT_RE = /\b(?:on|onto|at|above|below|under|near)\s+(?:my|the)\s+(?:(?:left|right|inner|outer|upper|lower|front|back|anterior|posterior|mid)\s+)*(?:forearm|wrist|hand|arm|bicep|tricep|elbow|shoulder|deltoid|collarbone|chest|pec|ribs|stomach|abdomen|back|neck|thigh|knee|shin|calf|ankle|foot|achilles|hip|buttock|scalp)\b.*/i;

/** Extract just the artwork subject by stripping a trailing body-placement phrase if present. */
export function extractSubject(message: string): string {
  const cleaned = message.trim().replace(/^(draw|create|generate|make|design)\s+(me\s+)?/i, "");
  const split = cleaned.replace(PLACEMENT_SPLIT_RE, "").trim().replace(/[,\-–]+$/, "").trim();
  return split || cleaned;
}

/** Route a chat message given whether a tattoo design is already active. */
export function routeStudioMessage(message: string, hasActiveDesign: boolean): StudioAction {
  const text = message.trim();
  if (PREVIEW_RE.test(text)) return { kind: "preview_skin" };
  if (DECOMPOSE_RE.test(text)) return { kind: "decompose" };
  const listMatch = text.match(LIST_POSES_RE);
  if (listMatch) return { kind: "list_poses", filter: listMatch[1]?.trim() };
  const setMatch = text.match(SET_POSE_RE);
  if (setMatch) return { kind: "set_pose", poseQuery: setMatch[1].replace(/\s+pose$/i, "").trim() };
  if (DIRECT_POSTURE_RE.test(text) && !PLACEMENT_SPLIT_RE.test(text)) {
    return { kind: "set_pose", poseQuery: text };
  }
  if (hasActiveDesign && (MOVE_LEAD_RE.test(text) || PURE_PLACEMENT_RE.test(text))) {
    return { kind: "move", placementText: text };
  }
  if (hasActiveDesign && EDIT_LEAD_RE.test(text)) {
    return { kind: "edit", instruction: text };
  }
  const subject = extractSubject(text);
  const placementMatch = text.match(PLACEMENT_SPLIT_RE);
  return {
    kind: "create",
    subject,
    placementText: placementMatch ? placementMatch[0] : text,
  };
}
