import assert from "node:assert";
import {
  TOKEN_TIERS,
  TOKEN_TIER_LEGEND,
  UNKNOWN_TOKEN_TIER,
  resolveTokenTier,
} from "../constants.ts";
import { adaptCanonicalAnalysisResponse } from "../../services/hallucisense-api.ts";

console.log("Running TOKEN_TIERS & Abstention Heatmap Tests...");

// 1. Every expected tier must be mapped explicitly
const EXPECTED_TIERS = [
  "GREEN",
  "YELLOW",
  "ORANGE",
  "RED",
  "VERIFIED",
  "NEEDS_VERIFICATION",
  "LIKELY_HALLUCINATED",
  "INSUFFICIENT_EVIDENCE",
  "UNVERIFIABLE",
] as const;

assert.deepStrictEqual(
  Object.keys(TOKEN_TIERS).sort(),
  [...EXPECTED_TIERS].sort(),
  "TOKEN_TIERS must explicitly map the exact 9 expected tiers"
);

// 2. Colors per tier group
assert.strictEqual(resolveTokenTier({ tier: "GREEN" }).color, "#10B981");
assert.strictEqual(resolveTokenTier({ tier: "VERIFIED" }).color, "#10B981");
assert.strictEqual(resolveTokenTier({ tier: "YELLOW" }).color, "#F59E0B");
assert.strictEqual(resolveTokenTier({ tier: "NEEDS_VERIFICATION" }).color, "#F59E0B");
assert.strictEqual(resolveTokenTier({ tier: "ORANGE" }).color, "#F97316");
assert.strictEqual(resolveTokenTier({ tier: "RED" }).color, "#EF4444");
assert.strictEqual(resolveTokenTier({ tier: "LIKELY_HALLUCINATED" }).color, "#EF4444");

// 3. Abstained tiers map to neutral gray
for (const abstainedTier of ["INSUFFICIENT_EVIDENCE", "UNVERIFIABLE"] as const) {
  const style = resolveTokenTier({ tier: abstainedTier });
  assert.strictEqual(style.color, "#6B7280", `${abstainedTier} must render gray`);
  assert.strictEqual(style.isAbstained, true, `${abstainedTier} must be marked abstained`);
  assert.strictEqual(style.cssClass, "token-abstained");
}

// 4. Unknown / missing / prototype tiers MUST NOT fall back to green
for (const unknown of ["UNKNOWN_TIER", "MODERATE_RISK", "", "__proto__", "toString", "constructor"]) {
  const style = resolveTokenTier({ tier: unknown });
  assert.strictEqual(style, UNKNOWN_TOKEN_TIER, `Tier "${unknown}" must map to UNKNOWN_TOKEN_TIER`);
  assert.notStrictEqual(style.color, "#10B981", `Tier "${unknown}" must never fall back to green`);
  assert.strictEqual(style.color, "#6B7280");
  assert.strictEqual(style.isAbstained, true);
}

assert.strictEqual(resolveTokenTier({}).color, "#6B7280");
assert.notStrictEqual(resolveTokenTier({ tier: undefined }).color, "#10B981");
assert.strictEqual(resolveTokenTier({ is_hallucination_suspect: true }).color, "#EF4444");

// 5. Legend stays deduplicated at 5 semantic entries
assert.strictEqual(TOKEN_TIER_LEGEND.length, 5);

// 6. Router -> ResultDashboard adapter preserves canonical token_heatmap tier values verbatim
const adapted = adaptCanonicalAnalysisResponse({
  trace_id: "TRACE_ABSTAIN",
  overall_h_score: 0.5,
  risk_level: "INSUFFICIENT_EVIDENCE",
  confidence: 0.0,
  pillar_scores: { retrieval: 0.5, confidence: null, consistency: null },
  processing_time_ms: 42,
  token_heatmap: [
    { token: "Claim A", score: 0.5, tier: "INSUFFICIENT_EVIDENCE", color_hex: "#6B7280" },
    { token: "Claim B", score: 0.5, tier: "UNVERIFIABLE", color_hex: "#6B7280" },
    { token: "Claim C", score: 0.1, tier: "VERIFIED", color_hex: "#10B981" },
    { token: "Claim D", score: 0.4, tier: "NEEDS_VERIFICATION", color_hex: "#F59E0B" },
    { token: "Claim E", score: 0.85, tier: "LIKELY_HALLUCINATED", color_hex: "#EF4444" },
  ],
});

assert.deepStrictEqual(
  (adapted.token_heatmap || []).map((t) => resolveTokenTier(t).color),
  ["#6B7280", "#6B7280", "#10B981", "#F59E0B", "#EF4444"]
);

console.log("✓ TOKEN_TIERS & abstention heatmap tests passed.");
