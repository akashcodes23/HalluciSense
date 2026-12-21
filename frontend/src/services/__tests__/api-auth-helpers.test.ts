import assert from 'node:assert';
import {
  extractAuthErrorMessage,
  shouldSkipAuthRefresh,
} from '../api-auth-helpers.ts';

console.log('Running Frontend 401 Interceptor Helper Tests...');

// 1. Auth endpoints skipped by 401 refresh/logout interceptor
assert.strictEqual(shouldSkipAuthRefresh('/auth/login'), true);
assert.strictEqual(shouldSkipAuthRefresh('/auth/register'), true);
assert.strictEqual(shouldSkipAuthRefresh('/auth/refresh'), true);
assert.strictEqual(shouldSkipAuthRefresh('/auth/login/'), true);
assert.strictEqual(shouldSkipAuthRefresh('/auth/login?next=/chat'), true);
assert.strictEqual(
  shouldSkipAuthRefresh('https://hallucisense-production.up.railway.app/api/v1/auth/login'),
  true
);
assert.strictEqual(
  shouldSkipAuthRefresh('https://example.com/api/v1/auth/register?src=web'),
  true
);
assert.strictEqual(
  shouldSkipAuthRefresh('https://example.com/api/v1/auth/refresh'),
  true
);

// 2. Near-miss paths and non-bypass prefixes must NOT skip refresh/logout
assert.strictEqual(shouldSkipAuthRefresh('/auth/login-history'), false);
assert.strictEqual(shouldSkipAuthRefresh('/auth/login2'), false);
assert.strictEqual(shouldSkipAuthRefresh('/users/auth/login'), false);
assert.strictEqual(shouldSkipAuthRefresh('/api/v1/proxy/auth/login'), false);
assert.strictEqual(shouldSkipAuthRefresh('/auth/register-invite'), false);
assert.strictEqual(shouldSkipAuthRefresh('/auth/refresh-token'), false);
assert.strictEqual(shouldSkipAuthRefresh('/auth/me'), false);
assert.strictEqual(shouldSkipAuthRefresh('/chats'), false);
assert.strictEqual(shouldSkipAuthRefresh('/users/me'), false);
assert.strictEqual(shouldSkipAuthRefresh('/auth/logout'), false);
assert.strictEqual(shouldSkipAuthRefresh(undefined), false);
assert.strictEqual(shouldSkipAuthRefresh(''), false);

// 3. Backend error extraction supports both { message, details } and { detail }
assert.strictEqual(
  extractAuthErrorMessage(
    { status: 'error', error_code: 'BAD_REQUEST', message: 'Invalid email or password.' },
    'Invalid credentials.'
  ),
  'Invalid email or password.'
);
assert.strictEqual(
  extractAuthErrorMessage({ detail: 'Legacy detail error.' }, 'Fallback'),
  'Legacy detail error.'
);
assert.strictEqual(
  extractAuthErrorMessage({ detail: [{ msg: 'Field required' }] }, 'Fallback'),
  'Field required'
);
assert.strictEqual(
  extractAuthErrorMessage({ details: [{ msg: 'Password too short' }] }, 'Fallback'),
  'Password too short'
);
assert.strictEqual(extractAuthErrorMessage(null, 'Invalid credentials.'), 'Invalid credentials.');
assert.strictEqual(extractAuthErrorMessage({}, 'Invalid credentials.'), 'Invalid credentials.');

console.log('✓ All frontend 401 interceptor helper tests passed.');
