/**
 * Pure helpers for auth interceptor bypass rules and backend error extraction.
 * Kept dependency-free so Node's --experimental-strip-types tests can import them directly.
 */

const AUTH_BYPASS_PATHS = new Set(['/auth/login', '/auth/register', '/auth/refresh']);

function extractPathname(rawUrl: string): string {
  const withoutQuery = rawUrl.split('?', 1)[0].split('#', 1)[0].trim();
  if (!withoutQuery) return '';
  if (withoutQuery.startsWith('http://') || withoutQuery.startsWith('https://')) {
    try {
      return new URL(withoutQuery).pathname;
    } catch {
      return withoutQuery;
    }
  }
  return withoutQuery;
}

/**
 * Return true only for exact auth endpoint paths (optionally prefixed by /api/vN)
 * whose 401 responses must NOT trigger token refresh or logout logic.
 */
export function shouldSkipAuthRefresh(url?: string): boolean {
  if (!url) return false;
  const pathname = extractPathname(url)
    .replace(/\/+$/, '')
    .replace(/^\/api\/v\d+(?=\/)/, '');
  return AUTH_BYPASS_PATHS.has(pathname);
}

/**
 * Extract a human-readable error message from either FastAPI's `{ detail }`
 * or HalluciSense's global handler `{ message, details }` error shapes.
 */
export function extractAuthErrorMessage(data: unknown, fallback: string): string {
  if (!data || typeof data !== 'object') return fallback;
  const rec = data as Record<string, unknown>;

  if (typeof rec.message === 'string' && rec.message.trim()) {
    return rec.message.trim();
  }
  if (typeof rec.detail === 'string' && rec.detail.trim()) {
    return rec.detail.trim();
  }
  if (Array.isArray(rec.detail) && rec.detail.length > 0) {
    const msg = (rec.detail[0] as Record<string, unknown> | undefined)?.msg;
    if (typeof msg === 'string' && msg.trim()) return msg.trim();
  }
  if (Array.isArray(rec.details) && rec.details.length > 0) {
    const msg = (rec.details[0] as Record<string, unknown> | undefined)?.msg;
    if (typeof msg === 'string' && msg.trim()) return msg.trim();
  }
  return fallback;
}
