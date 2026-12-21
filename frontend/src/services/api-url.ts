// Shared API URL normalization and resolution helpers.
// Keep this module dependency-free and erasable-TS compatible so Node's
// --experimental-strip-types test runner can import it directly.

export interface ApiEnv {
  NEXT_PUBLIC_API_BASE_URL?: string;
  NEXT_PUBLIC_API_URL?: string;
  NODE_ENV?: string;
}

const LOCALHOST_HOSTNAMES = new Set([
  "localhost",
  "127.0.0.1",
  "0.0.0.0",
  "::1",
  "[::1]",
]);

const STALE_BACKEND_HOSTNAMES = new Set([
  "hallucisense-api.onrender.com",
]);

function stripTrailingApiV1(value: string): string {
  let result = value.trim().replace(/\/+$/, "");
  while (/\/api\/v1$/i.test(result)) {
    result = result.slice(0, -"/api/v1".length).replace(/\/+$/, "");
  }
  return result;
}

/**
 * Normalize a backend origin/base URL (without /api/v1 or trailing slash).
 * Returns "" for empty or invalid non-HTTP(S) URLs.
 */
export function normalizeApiBaseUrl(raw: string | null | undefined): string {
  if (!raw) {
    return "";
  }
  const stripped = stripTrailingApiV1(raw);
  if (!stripped || /\s/.test(stripped)) {
    return "";
  }
  let parsed: URL;
  try {
    parsed = new URL(stripped);
  } catch {
    return "";
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return "";
  }
  if (parsed.username || parsed.password || parsed.search || parsed.hash) {
    return "";
  }
  const cleanPath = stripTrailingApiV1(parsed.pathname);
  return `${parsed.origin}${cleanPath}`.replace(/\/+$/, "");
}

export function isLocalhostUrl(raw: string | null | undefined): boolean {
  const normalized = normalizeApiBaseUrl(raw);
  if (!normalized) {
    return false;
  }
  try {
    const parsed = new URL(normalized);
    return LOCALHOST_HOSTNAMES.has(parsed.hostname.toLowerCase());
  } catch {
    return false;
  }
}

export function isStaleStoredApiUrl(
  raw: string | null | undefined,
  isProduction: boolean
): boolean {
  const normalized = normalizeApiBaseUrl(raw);
  if (!normalized) {
    return true;
  }
  let hostname = "";
  try {
    hostname = new URL(normalized).hostname.toLowerCase();
  } catch {
    return true;
  }
  if (STALE_BACKEND_HOSTNAMES.has(hostname)) {
    return true;
  }
  if (isProduction && LOCALHOST_HOSTNAMES.has(hostname)) {
    return true;
  }
  return false;
}

function getProcessEnv(): ApiEnv {
  return {
    NEXT_PUBLIC_API_BASE_URL: process.env.NEXT_PUBLIC_API_BASE_URL,
    NEXT_PUBLIC_API_URL: process.env.NEXT_PUBLIC_API_URL,
    NODE_ENV: process.env.NODE_ENV,
  };
}

/**
 * Resolve backend base URL (no /api/v1 suffix) from environment variables.
 * Never falls back to localhost; returns "" when unset so same-origin rewrites can apply.
 */
export function resolveEnvApiBaseUrl(env?: ApiEnv): string {
  const resolvedEnv = env ?? getProcessEnv();
  const baseCandidate = normalizeApiBaseUrl(resolvedEnv.NEXT_PUBLIC_API_BASE_URL);
  if (baseCandidate) {
    return baseCandidate;
  }
  const apiCandidate = normalizeApiBaseUrl(resolvedEnv.NEXT_PUBLIC_API_URL);
  if (apiCandidate) {
    return apiCandidate;
  }
  return "";
}

/**
 * Resolve versioned API URL ending with exactly one /api/v1 suffix.
 * Never falls back to localhost; returns "/api/v1" when unset.
 */
export function resolveEnvApiV1Url(env?: ApiEnv): string {
  const resolvedEnv = env ?? getProcessEnv();
  const apiCandidate = normalizeApiBaseUrl(resolvedEnv.NEXT_PUBLIC_API_URL);
  if (apiCandidate) {
    return `${apiCandidate}/api/v1`;
  }
  const baseCandidate = normalizeApiBaseUrl(resolvedEnv.NEXT_PUBLIC_API_BASE_URL);
  if (baseCandidate) {
    return `${baseCandidate}/api/v1`;
  }
  return "/api/v1";
}

/**
 * Resolve backend base URL for browser clients, honoring non-stale localStorage overrides.
 */
export function resolveClientApiBaseUrl(options?: {
  storedUrl?: string | null;
  env?: ApiEnv;
}): string {
  const resolvedEnv = options?.env ?? getProcessEnv();
  const isProd = resolvedEnv.NODE_ENV === "production";
  if (options?.storedUrl && !isStaleStoredApiUrl(options.storedUrl, isProd)) {
    return normalizeApiBaseUrl(options.storedUrl);
  }
  return resolveEnvApiBaseUrl(resolvedEnv);
}

/**
 * Validate and normalize the URL entered in Settings -> Test Ping.
 */
export function validatePingTargetUrl(
  raw: string
): { ok: true; target: string } | { ok: false; error: string } {
  const trimmed = raw.trim();
  if (!trimmed) {
    return { ok: false, error: "Enter a valid backend URL first." };
  }
  const target = normalizeApiBaseUrl(trimmed);
  if (!target) {
    return { ok: false, error: "Invalid backend URL format (use http:// or https://)." };
  }
  return { ok: true, target };
}
