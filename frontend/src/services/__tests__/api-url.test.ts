import assert from "node:assert";
import fs from "node:fs";
import path from "node:path";
import {
  isLocalhostUrl,
  isStaleStoredApiUrl,
  normalizeApiBaseUrl,
  resolveClientApiBaseUrl,
  resolveEnvApiBaseUrl,
  resolveEnvApiV1Url,
  validatePingTargetUrl,
} from "../api-url.ts";

console.log("Running Frontend API URL Normalization & Resolution Tests...");

const PROD_BACKEND = "https://halluci-sense.onrender.com";

// 1. Normalization
assert.strictEqual(normalizeApiBaseUrl(`  ${PROD_BACKEND}/  `), PROD_BACKEND);
assert.strictEqual(normalizeApiBaseUrl(`${PROD_BACKEND}/api/v1`), PROD_BACKEND);
assert.strictEqual(normalizeApiBaseUrl(`${PROD_BACKEND}/api/v1/`), PROD_BACKEND);
assert.strictEqual(
  normalizeApiBaseUrl(`${PROD_BACKEND}/api/v1/api/v1/`),
  PROD_BACKEND,
  "Duplicate /api/v1 suffixes must be stripped"
);
assert.strictEqual(normalizeApiBaseUrl("http://localhost:8000/api/v1/"), "http://localhost:8000");
assert.strictEqual(normalizeApiBaseUrl("ftp://invalid.example.com"), "");
assert.strictEqual(normalizeApiBaseUrl("not-a-url"), "");
assert.strictEqual(normalizeApiBaseUrl("https://user:pass@halluci-sense.onrender.com"), "");
assert.strictEqual(normalizeApiBaseUrl(`${PROD_BACKEND}?token=secret`), "");
assert.strictEqual(normalizeApiBaseUrl("   "), "");

// 2. Env base URL resolution (no /api/v1 suffix)
assert.strictEqual(
  resolveEnvApiBaseUrl({
    NEXT_PUBLIC_API_BASE_URL: `${PROD_BACKEND}/`,
    NEXT_PUBLIC_API_URL: `${PROD_BACKEND}/api/v1`,
    NODE_ENV: "production",
  }),
  PROD_BACKEND
);
assert.strictEqual(
  resolveEnvApiBaseUrl({
    NEXT_PUBLIC_API_BASE_URL: `${PROD_BACKEND}/api/v1/api/v1/`,
    NODE_ENV: "production",
  }),
  PROD_BACKEND
);
assert.strictEqual(
  resolveEnvApiBaseUrl({
    NEXT_PUBLIC_API_URL: `${PROD_BACKEND}/api/v1/`,
    NODE_ENV: "production",
  }),
  PROD_BACKEND
);
assert.strictEqual(
  resolveEnvApiBaseUrl({ NODE_ENV: "production" }),
  "",
  "Production must never fall back to localhost when env is unset"
);

// 3. Env /api/v1 URL resolution (exactly one /api/v1 suffix, no duplicates)
assert.strictEqual(
  resolveEnvApiV1Url({
    NEXT_PUBLIC_API_URL: `${PROD_BACKEND}/api/v1/api/v1/`,
    NODE_ENV: "production",
  }),
  `${PROD_BACKEND}/api/v1`
);
assert.strictEqual(
  resolveEnvApiV1Url({
    NEXT_PUBLIC_API_URL: PROD_BACKEND,
    NODE_ENV: "production",
  }),
  `${PROD_BACKEND}/api/v1`
);
assert.strictEqual(
  resolveEnvApiV1Url({
    NEXT_PUBLIC_API_BASE_URL: `${PROD_BACKEND}/api/v1/`,
    NODE_ENV: "production",
  }),
  `${PROD_BACKEND}/api/v1`
);
assert.strictEqual(
  resolveEnvApiV1Url({ NODE_ENV: "production" }),
  "/api/v1",
  "Production must never fall back to localhost /api/v1 when env is unset"
);

// 4. Stale localStorage rejection
assert.strictEqual(isLocalhostUrl("http://localhost:8000"), true);
assert.strictEqual(isLocalhostUrl("http://127.0.0.1:8000"), true);
assert.strictEqual(isLocalhostUrl(PROD_BACKEND), false);

assert.strictEqual(isStaleStoredApiUrl("http://localhost:8000", true), true);
assert.strictEqual(isStaleStoredApiUrl("http://localhost:8000", false), false);
assert.strictEqual(isStaleStoredApiUrl("http://127.0.0.1:8000", true), true);
assert.strictEqual(isStaleStoredApiUrl("https://hallucisense-production.up.railway.app", true), false);
assert.strictEqual(isStaleStoredApiUrl("https://hallucisense-api.onrender.com", true), true);
assert.strictEqual(isStaleStoredApiUrl("invalid-url", true), true);
assert.strictEqual(isStaleStoredApiUrl(PROD_BACKEND, true), false);

assert.strictEqual(
  resolveClientApiBaseUrl({
    storedUrl: "http://localhost:8000",
    env: { NEXT_PUBLIC_API_BASE_URL: PROD_BACKEND, NODE_ENV: "production" },
  }),
  PROD_BACKEND,
  "Stale localhost localStorage must not override production backend"
);
assert.strictEqual(
  resolveClientApiBaseUrl({
    storedUrl: "https://hallucisense-api.onrender.com",
    env: { NEXT_PUBLIC_API_BASE_URL: PROD_BACKEND, NODE_ENV: "production" },
  }),
  PROD_BACKEND,
  "Stale placeholder Render hostname must not override production backend"
);
assert.strictEqual(
  resolveClientApiBaseUrl({
    storedUrl: `${PROD_BACKEND}/api/v1/`,
    env: { NEXT_PUBLIC_API_BASE_URL: PROD_BACKEND, NODE_ENV: "production" },
  }),
  PROD_BACKEND,
  "Stored URL with /api/v1 must normalize cleanly without duplicate prefix"
);
assert.strictEqual(
  resolveClientApiBaseUrl({
    storedUrl: "https://staging-hallucisense.onrender.com/",
    env: { NEXT_PUBLIC_API_BASE_URL: PROD_BACKEND, NODE_ENV: "production" },
  }),
  "https://staging-hallucisense.onrender.com"
);

// 5. Settings -> Test Ping validation (uses unsaved input)
const pingOk = validatePingTargetUrl(` ${PROD_BACKEND}/api/v1/ `);
assert.deepStrictEqual(pingOk, { ok: true, target: PROD_BACKEND });
assert.strictEqual(validatePingTargetUrl("   ").ok, false);
assert.strictEqual(validatePingTargetUrl("ftp://example.com").ok, false);

// Verify Settings page pings the normalized unsaved apiUrl state directly rather than saved getHealth()
const settingsPath = path.resolve(
  import.meta.dirname,
  "../../app/(dashboard)/settings/page.tsx"
);
const settingsSource = fs.readFileSync(settingsPath, "utf8");
assert.ok(
  settingsSource.includes("validatePingTargetUrl(apiUrl)"),
  "Settings Test Ping must validate the current unsaved apiUrl input"
);
assert.ok(
  settingsSource.includes("fetch(`${target}/health`"),
  "Settings Test Ping must fetch /health directly against the unsaved target URL"
);
assert.ok(
  !settingsSource.includes("getHealth("),
  "Settings Test Ping must not call getHealth() (which reads localStorage instead of unsaved input)"
);

console.log("Frontend API URL Normalization & Resolution Tests: ALL PASSED!");
