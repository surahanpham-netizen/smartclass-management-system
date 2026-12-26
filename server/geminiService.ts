import { GoogleGenAI } from '@google/genai';

export type CognitiveLevel = 'Nhận biết' | 'Thông hiểu' | 'Vận dụng' | 'Vận dụng cao';
export type DifficultyLevel = 'Dễ' | 'Trung bình' | 'Khó';

export type GeminiErrorCode =
  | 'MISSING_API_KEY'
  | 'API_KEY_INVALID'
  | 'INVALID_ARGUMENT'
  | 'UNAUTHORIZED'
  | 'PERMISSION_DENIED'
  | 'NOT_FOUND'
  | 'RATE_LIMITED'
  | 'SERVER_ERROR'
  | 'SERVICE_UNAVAILABLE'
  | 'TIMEOUT'
  | 'NETWORK_ERROR'
  | 'INVALID_JSON'
  | 'UNKNOWN_ERROR';

export class GeminiServiceError extends Error {
  status: number;
  code: GeminiErrorCode;
  retryable: boolean;
  model: string;
  upstreamStatus?: number;

  constructor(params: {
    message: string;
    status: number;
    code: GeminiErrorCode;
    retryable?: boolean;
    model?: string;
    upstreamStatus?: number;
  }) {
    super(params.message);
    this.name = 'GeminiServiceError';
    this.status = params.status;
    this.code = params.code;
    this.retryable = Boolean(params.retryable);
    this.model = params.model || getConfiguredModel();
    this.upstreamStatus = params.upstreamStatus;
  }
}

// Paid-only models MUST NEVER be auto-selected as fallbacks without explicit opt-in.
const PAID_ONLY_MODELS = new Set([
  'gemini-4-carbon',
  'gemini-4-neon',
  'gemini-4-argon',
  'gemini-3-pro-image',
  'gemini-nano-banana-3',
  'gemini-3.1-flash-lite-image',
  'gemini-omni-1.2-flash',
  'genie-4',
  'lyria-4',
  'lyria-3.5',
  'lyria-3-clip-preview',
]);

// Preferred free-tier text + structured-output models (checked against live Models API when testing).
const PREFERRED_FREE_MODELS = [
  'gemini-3.8-flash',
  'gemini-helium',
  'gemini-4-hydrogen',
  'gemini-3.5-flash-lite',
];

export const DEFAULT_GEMINI_MODEL = 'gemini-helium';
const DEFAULT_TIMEOUT_MS = 45_000;
const CONNECTION_TEST_TIMEOUT_MS = 12_000;
const MAX_TRANSIENT_RETRIES = 2;
const MIN_REQUEST_GAP_MS = 800;

let cachedClient: GoogleGenAI | null = null;
let cachedKeyFingerprint = '';
let lastRequestAt = 0;
const inFlightFingerprints = new Map<string, Promise<unknown>>();

// Cached accessible model discovered strictly from live Models API (never faked)
let discoveredFreeModel: string | null = null;
let discoveredAt = 0;
const MODEL_CACHE_TTL_MS = 10 * 60 * 1000;

export function getRawApiKey(): string {
  return (process.env.GEMINI_API_KEY || '').trim();
}

export function isApiKeyConfigured(): boolean {
  const key = getRawApiKey();
  return Boolean(key && key !== 'MY_GEMINI_API_KEY');
}

export function isValidGeminiModelName(raw: string): boolean {
  const normalized = normalizeModelName(raw);
  if (!normalized || normalized.length < 6 || normalized.length > 64) return false;
  if (/^(AIza|AQ\.|sk-|__AI|ya29\.)/i.test(normalized)) return false;
  return /^gemini-[a-z0-9][a-z0-9._-]*$/i.test(normalized);
}

export function isModelExplicitlyConfigured(): boolean {
  const raw = (process.env.GEMINI_MODEL || '').trim();
  return isValidGeminiModelName(raw);
}

export function hasInvalidModelEnv(): boolean {
  const raw = (process.env.GEMINI_MODEL || '').trim();
  return Boolean(raw) && !isValidGeminiModelName(raw);
}

export function getConfiguredModel(): string {
  const envModel = (process.env.GEMINI_MODEL || '').trim();
  if (envModel && isValidGeminiModelName(envModel)) {
    return normalizeModelName(envModel);
  }
  if (discoveredFreeModel && Date.now() - discoveredAt < MODEL_CACHE_TTL_MS) {
    return discoveredFreeModel;
  }
  return DEFAULT_GEMINI_MODEL;
}

function normalizeModelName(name: string): string {
  return name.trim().replace(/^models\//i, '');
}

/**
 * Strip API keys, tokens, query strings with key=, and any invalid GEMINI_MODEL value from logs/errors.
 */
export function redactSecrets(input: string): string {
  let text = String(input || '');
  const currentKey = getRawApiKey();
  if (currentKey && currentKey.length >= 6) {
    text = text.split(currentKey).join('[REDACTED_KEY]');
  }
  const rawModel = (process.env.GEMINI_MODEL || '').trim();
  if (rawModel && !isValidGeminiModelName(rawModel) && rawModel.length >= 6) {
    text = text.split(rawModel).join('[REDACTED_INVALID_MODEL]');
  }
  text = text.replace(/AIza[0-9A-Za-z_\-]{20,}/g, '[REDACTED_KEY]');
  text = text.replace(/AQ\.[0-9A-Za-z._\-]{12,}/g, '[REDACTED_TOKEN]');
  text = text.replace(/ya29\.[0-9A-Za-z._\-]{12,}/g, '[REDACTED_TOKEN]');
  text = text.replace(/([?&](?:key|api_key|apiKey)=)[^&\s]+/gi, '$1[REDACTED]');
  text = text.replace(/(__AI[0-9A-Za-z_\-]{8,})/g, '[REDACTED_KEY]');
  return text;
}

function getKeyFingerprint(key: string): string {
  // Non-reversible short length+tag for client cache invalidation only (never logs key)
  return `len:${key.length}:h:${key.slice(-3)}`;
}

export function getAiClient(): GoogleGenAI {
  if (!isApiKeyConfigured()) {
    throw new GeminiServiceError({
      code: 'MISSING_API_KEY',
      status: 503,
      message:
        'Chưa cấu hình GEMINI_API_KEY trên máy chủ. Vui lòng thiết lập khóa Gemini API hợp lệ trong Settings > Secrets.',
    });
  }

  const key = getRawApiKey();
  const fp = getKeyFingerprint(key);
  if (!cachedClient || cachedKeyFingerprint !== fp) {
    cachedClient = new GoogleGenAI({
      apiKey: key,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
    cachedKeyFingerprint = fp;
    // Reset model discovery whenever API key changes
    discoveredFreeModel = null;
    discoveredAt = 0;
  }
  return cachedClient;
}

function parseUpstreamError(err: unknown): {
  status: number;
  apiReason: string;
  apiStatus: string;
  message: string;
} {
  const errObj = (err && typeof err === 'object' ? err : {}) as {
    status?: number;
    statusCode?: number;
    code?: string | number;
    message?: string;
    body?: string;
    name?: string;
  };

  let status =
    typeof errObj.status === 'number' && errObj.status >= 400
      ? errObj.status
      : typeof errObj.statusCode === 'number' && errObj.statusCode >= 400
      ? errObj.statusCode
      : 0;
  let message = String(errObj.message || '');
  let apiReason = '';
  let apiStatus = '';

  const candidates = [errObj.body, message];
  for (const rawCandidate of candidates) {
    if (!rawCandidate || typeof rawCandidate !== 'string') continue;
    const trimmed = rawCandidate.trim();
    const jsonStart = trimmed.search(/[\[{]/);
    if (jsonStart === -1) continue;
    try {
      const parsed = JSON.parse(trimmed.slice(jsonStart)) as
        | { error?: { code?: number; status?: string; message?: string; details?: Array<{ reason?: string }> } }
        | Array<{ error?: { code?: number; status?: string; message?: string; details?: Array<{ reason?: string }> } }>;
      const payload = Array.isArray(parsed) ? parsed[0]?.error : parsed?.error;
      if (payload) {
        if (typeof payload.code === 'number' && payload.code >= 400) status = payload.code;
        if (payload.status) apiStatus = String(payload.status);
        if (payload.message) message = String(payload.message);
        const reasonObj = Array.isArray(payload.details)
          ? payload.details.find((d) => typeof d?.reason === 'string')
          : undefined;
        if (reasonObj?.reason) apiReason = reasonObj.reason;
        break;
      }
    } catch {
      // ignore non-JSON payload
    }
  }

  return {
    status,
    apiReason,
    apiStatus,
    message: redactSecrets(message),
  };
}

export function classifyGeminiError(err: unknown, model = getConfiguredModel()): GeminiServiceError {
  if (err instanceof GeminiServiceError) return err;

  const errObj = (err && typeof err === 'object' ? err : {}) as {
    name?: string;
    code?: string;
    message?: string;
  };
  const errName = String(errObj.name || '');
  const errCode = String(errObj.code || '');
  const parsed = parseUpstreamError(err);
  const lowerMsg = parsed.message.toLowerCase();

  // Timeout errors
  if (
    errName === 'AbortError' ||
    errCode === 'ETIMEDOUT' ||
    lowerMsg.includes('timeout') ||
    lowerMsg.includes('timed out') ||
    lowerMsg.includes('quá thời gian')
  ) {
    return new GeminiServiceError({
      code: 'TIMEOUT',
      status: 504,
      upstreamStatus: 504,
      model,
      retryable: true,
      message:
        'Thời gian phản hồi từ Gemini AI quá lâu (timeout). Vui lòng giảm số lượng câu hỏi hoặc bấm thử lại.',
    });
  }

  // Network / DNS / connection errors
  if (
    errCode === 'ENOTFOUND' ||
    errCode === 'ECONNREFUSED' ||
    errCode === 'ECONNRESET' ||
    errCode === 'EAI_AGAIN' ||
    lowerMsg.includes('fetch failed') ||
    lowerMsg.includes('networkerror') ||
    lowerMsg.includes('socket hang up')
  ) {
    return new GeminiServiceError({
      code: 'NETWORK_ERROR',
      status: 502,
      model,
      retryable: true,
      message:
        'Không thể kết nối tới máy chủ Gemini API (lỗi mạng). Vui lòng kiểm tra kết nối và thử lại.',
    });
  }

  // Invalid JSON / schema output (only when not an HTTP 4xx/5xx upstream error)
  if (errName === 'SyntaxError' || (!parsed.status && lowerMsg.includes('json'))) {
    return new GeminiServiceError({
      code: 'INVALID_JSON',
      status: 502,
      model,
      retryable: false,
      message:
        'Kết quả Gemini AI trả về không đúng cấu trúc JSON yêu cầu. Vui lòng bấm tạo lại đề.',
    });
  }

  // Specific API key invalid (Google often returns HTTP 400 with reason API_KEY_INVALID)
  if (
    parsed.apiReason === 'API_KEY_INVALID' ||
    lowerMsg.includes('api key not valid') ||
    lowerMsg.includes('invalid api key') ||
    lowerMsg.includes('api_key_invalid')
  ) {
    const invalidModelHint = hasInvalidModelEnv()
      ? ' Lưu ý: biến GEMINI_MODEL hiện không phải tên model hợp lệ (có thể bị dán nhầm khóa API).'
      : '';
    return new GeminiServiceError({
      code: 'API_KEY_INVALID',
      status: 400,
      upstreamStatus: parsed.status || 400,
      model,
      retryable: false,
      message:
        `Khóa GEMINI_API_KEY chưa hợp lệ (HTTP 400 – API_KEY_INVALID). Vui lòng kiểm tra lại và cập nhật khóa hợp lệ trong Settings > Secrets.${invalidModelHint}`,
    });
  }

  if (parsed.status === 400 || parsed.apiStatus === 'INVALID_ARGUMENT') {
    return new GeminiServiceError({
      code: 'INVALID_ARGUMENT',
      status: 400,
      upstreamStatus: 400,
      model,
      retryable: false,
      message: `Yêu cầu gửi tới Gemini API chưa hợp lệ (HTTP 400): ${
        parsed.message || 'Vui lòng kiểm tra dữ liệu đầu vào trên biểu mẫu.'
      }`,
    });
  }

  if (parsed.status === 401 || parsed.apiStatus === 'UNAUTHENTICATED') {
    return new GeminiServiceError({
      code: 'UNAUTHORIZED',
      status: 401,
      upstreamStatus: 401,
      model,
      retryable: false,
      message:
        'Lỗi xác thực Gemini API (HTTP 401). Vui lòng kiểm tra khóa GEMINI_API_KEY trong Settings > Secrets.',
    });
  }

  if (parsed.status === 403 || parsed.apiStatus === 'PERMISSION_DENIED') {
    return new GeminiServiceError({
      code: 'PERMISSION_DENIED',
      status: 403,
      upstreamStatus: 403,
      model,
      retryable: false,
      message:
        'API key hoặc dự án Google Cloud chưa có quyền truy cập Gemini API (HTTP 403 – PERMISSION_DENIED). Vui lòng kiểm tra quyền truy cập và cấu hình trong Settings > Secrets.',
    });
  }

  if (parsed.status === 404 || parsed.apiStatus === 'NOT_FOUND') {
    return new GeminiServiceError({
      code: 'NOT_FOUND',
      status: 404,
      upstreamStatus: 404,
      model,
      retryable: false,
      message: `Model "${model}" hoặc endpoint Gemini API không khả dụng với API key hiện tại (HTTP 404). Vui lòng kiểm tra biến GEMINI_MODEL hoặc quyền truy cập model.`,
    });
  }

  if (parsed.status === 429 || parsed.apiStatus === 'RESOURCE_EXHAUSTED') {
    return new GeminiServiceError({
      code: 'RATE_LIMITED',
      status: 429,
      upstreamStatus: 429,
      model,
      retryable: false, // Do NOT repeatedly retry quota exhaustion
      message:
        'Đã vượt hạn mức sử dụng Gemini API (HTTP 429 – RESOURCE_EXHAUSTED). Vui lòng chờ một lúc hoặc kiểm tra gói/hạn mức API key trong Settings > Secrets.',
    });
  }

  if (parsed.status === 503 || parsed.apiStatus === 'UNAVAILABLE' || lowerMsg.includes('high demand')) {
    return new GeminiServiceError({
      code: 'SERVICE_UNAVAILABLE',
      status: 503,
      upstreamStatus: 503,
      model,
      retryable: true,
      message: `Dịch vụ Gemini AI (model ${model}) đang tạm quá tải (HTTP 503). Vui lòng thử lại sau vài giây.`,
    });
  }

  if (parsed.status >= 500) {
    return new GeminiServiceError({
      code: 'SERVER_ERROR',
      status: parsed.status,
      upstreamStatus: parsed.status,
      model,
      retryable: true,
      message: `Máy chủ Gemini AI gặp sự cố tạm thời (HTTP ${parsed.status}). Vui lòng thử lại sau giây lát.`,
    });
  }

  return new GeminiServiceError({
    code: 'UNKNOWN_ERROR',
    status: 500,
    upstreamStatus: parsed.status || undefined,
    model,
    retryable: false,
    message: parsed.message || 'Đã xảy ra lỗi không xác định khi gọi Gemini AI.',
  });
}

async function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<T>((_resolve, reject) => {
        timer = setTimeout(() => {
          const err = new Error(`Gemini request timed out after ${timeoutMs}ms`);
          err.name = 'AbortError';
          reject(err);
        }, timeoutMs);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function executeWithRetry<T>(
  operationName: string,
  model: string,
  fn: () => Promise<T>,
  options?: { timeoutMs?: number; maxRetries?: number }
): Promise<T> {
  const timeoutMs = options?.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const maxRetries = options?.maxRetries ?? MAX_TRANSIENT_RETRIES;

  // Light rate-limit spacing to prevent burst calls
  const now = Date.now();
  const waitMs = Math.max(0, MIN_REQUEST_GAP_MS - (now - lastRequestAt));
  if (waitMs > 0) {
    await new Promise((r) => setTimeout(r, waitMs));
  }
  lastRequestAt = Date.now();

  let lastClassified: GeminiServiceError | null = null;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await withTimeout(fn(), timeoutMs);
    } catch (err) {
      const classified = classifyGeminiError(err, model);
      lastClassified = classified;
      console.error(
        `[Gemini] ${operationName} failed (attempt ${attempt + 1}/${maxRetries + 1}, model=${model}, code=${classified.code}, status=${classified.status}): ${redactSecrets(classified.message)}`
      );

      // Only retry transient server/network errors with bounded backoff; never retry invalid key or quota errors
      if (!classified.retryable || attempt === maxRetries) {
        throw classified;
      }
      const backoffMs = 1000 * Math.pow(2, attempt);
      await new Promise((r) => setTimeout(r, backoffMs));
    }
  }
  throw (
    lastClassified ||
    new GeminiServiceError({
      code: 'UNKNOWN_ERROR',
      status: 500,
      model,
      message: 'Yêu cầu Gemini AI thất bại.',
    })
  );
}

async function deduplicateInFlight<T>(fingerprint: string, fn: () => Promise<T>): Promise<T> {
  const existing = inFlightFingerprints.get(fingerprint);
  if (existing) {
    return existing as Promise<T>;
  }
  const promise = fn().finally(() => {
    inFlightFingerprints.delete(fingerprint);
  });
  inFlightFingerprints.set(fingerprint, promise);
  return promise;
}

export function extractJsonFromText<T>(raw: string | undefined): T {
  const trimmed = (raw ?? '').trim();
  if (!trimmed) {
    throw new GeminiServiceError({
      code: 'INVALID_JSON',
      status: 502,
      message: 'Gemini AI trả về nội dung rỗng thay vì JSON hợp lệ.',
    });
  }

  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
  const candidate = (fenceMatch ? fenceMatch[1] : trimmed).trim();

  try {
    return JSON.parse(candidate) as T;
  } catch {
    // Fallback: locate outer JSON array or object
    const objMatch = candidate.match(/([\{\[][\s\S]*[\}\]])/);
    if (objMatch) {
      try {
        return JSON.parse(objMatch[1]) as T;
      } catch {
        // fall through to throw INVALID_JSON
      }
    }
    throw new GeminiServiceError({
      code: 'INVALID_JSON',
      status: 502,
      message: 'Kết quả Gemini AI trả về không đúng cấu trúc JSON hợp lệ. Vui lòng thử tạo lại đề.',
    });
  }
}

export function getGeminiStatus() {
  const configured = isApiKeyConfigured();
  const validExplicit = isModelExplicitlyConfigured()
    ? normalizeModelName(process.env.GEMINI_MODEL || '')
    : null;
  return {
    configured,
    model: getConfiguredModel(),
    modelSource: validExplicit
      ? 'env'
      : discoveredFreeModel
      ? 'models_api'
      : 'default',
    explicitModel: validExplicit,
    defaultModel: DEFAULT_GEMINI_MODEL,
    invalidModelEnvIgnored: hasInvalidModelEnv(),
  };
}

export interface GeminiConnectionTestResult {
  ok: boolean;
  configured: boolean;
  model: string;
  modelSource: 'env' | 'models_api' | 'default';
  latencyMs: number;
  responsePreview?: string;
  availableFreeModels: string[];
  errorCode?: GeminiErrorCode;
  errorStatus?: number;
  error?: string;
  checkedAt: string;
}

/**
 * Performs a real Gemini Models API query and a minimal real text generation probe.
 * Never returns a fake success state and never leaks GEMINI_API_KEY.
 */
export async function testGeminiConnection(): Promise<GeminiConnectionTestResult> {
  const checkedAt = new Date().toISOString();
  const startedAt = Date.now();
  const initialModel = getConfiguredModel();
  const configured = isApiKeyConfigured();

  if (!configured) {
    return {
      ok: false,
      configured: false,
      model: initialModel,
      modelSource: isModelExplicitlyConfigured() ? 'env' : 'default',
      latencyMs: Date.now() - startedAt,
      availableFreeModels: [],
      errorCode: 'MISSING_API_KEY',
      errorStatus: 503,
      error:
        'Chưa cấu hình GEMINI_API_KEY trên máy chủ. Vui lòng thêm API key hợp lệ trong Settings > Secrets.',
      checkedAt,
    };
  }

  let ai: GoogleGenAI;
  try {
    ai = getAiClient();
  } catch (err) {
    const classified = classifyGeminiError(err, initialModel);
    return {
      ok: false,
      configured: false,
      model: initialModel,
      modelSource: isModelExplicitlyConfigured() ? 'env' : 'default',
      latencyMs: Date.now() - startedAt,
      availableFreeModels: [],
      errorCode: classified.code,
      errorStatus: classified.status,
      error: classified.message,
      checkedAt,
    };
  }

  // Step 1: Query real Gemini Models API to discover accessible models
  let availableFreeModels: string[] = [];
  let modelToTest = initialModel;
  let modelSource: 'env' | 'models_api' | 'default' = isModelExplicitlyConfigured()
    ? 'env'
    : 'default';

  try {
    const listPager = await withTimeout(ai.models.list(), CONNECTION_TEST_TIMEOUT_MS);
    const listedNames: string[] = [];
    for await (const m of listPager) {
      if (m?.name) {
        const clean = normalizeModelName(m.name);
        listedNames.push(clean);
      }
      if (listedNames.length >= 120) break;
    }

    const listedSet = new Set(listedNames);
    availableFreeModels = listedNames.filter(
      (n) =>
        /^gemini/i.test(n) &&
        !PAID_ONLY_MODELS.has(n) &&
        !/image|tts|audio|live|transcribe|embedding|omni|veo|lyria|genie|decision/i.test(n)
    );

    // Strictly honor explicit GEMINI_MODEL env var; otherwise pick best accessible free-tier model
    if (!isModelExplicitlyConfigured()) {
      const matched = PREFERRED_FREE_MODELS.find((m) => listedSet.has(m));
      if (matched) {
        modelToTest = matched;
        discoveredFreeModel = matched;
        discoveredAt = Date.now();
        modelSource = 'models_api';
      }
    }
  } catch (err) {
    const classified = classifyGeminiError(err, initialModel);
    return {
      ok: false,
      configured: true,
      model: initialModel,
      modelSource,
      latencyMs: Date.now() - startedAt,
      availableFreeModels: [],
      errorCode: classified.code,
      errorStatus: classified.status,
      error: classified.message,
      checkedAt,
    };
  }

  // Step 2: Send a minimal real request using Interactions API
  try {
    const interaction = await withTimeout(
      ai.interactions.create({
        model: modelToTest,
        input: 'Trả lời ngắn gọn đúng 1 từ: OK',
        store: false,
        generation_config: {
          thinking_level: modelToTest === 'gemini-helium' ? 'minimal' : 'low',
        },
      }),
      CONNECTION_TEST_TIMEOUT_MS
    );

    const preview = (interaction.output_text || '').trim().slice(0, 60);
    if (!preview) {
      throw new GeminiServiceError({
        code: 'UNKNOWN_ERROR',
        status: 502,
        model: modelToTest,
        message: 'Gemini API phản hồi nhưng không có nội dung văn bản trả về.',
      });
    }

    return {
      ok: true,
      configured: true,
      model: modelToTest,
      modelSource,
      latencyMs: Date.now() - startedAt,
      responsePreview: preview,
      availableFreeModels: availableFreeModels.slice(0, 12),
      checkedAt,
    };
  } catch (err) {
    const classified = classifyGeminiError(err, modelToTest);
    return {
      ok: false,
      configured: true,
      model: modelToTest,
      modelSource,
      latencyMs: Date.now() - startedAt,
      availableFreeModels: availableFreeModels.slice(0, 12),
      errorCode: classified.code,
      errorStatus: classified.status,
      error: classified.message,
      checkedAt,
    };
  }
}

export interface GeminiStructuredCallParams {
  operationName: string;
  input: string;
  systemInstruction: string;
  schema: Record<string, unknown>;
  thinkingLevel?: 'minimal' | 'low' | 'medium' | 'high';
  timeoutMs?: number;
  fingerprint?: string;
}

export async function generateStructuredJson<T>(
  params: GeminiStructuredCallParams
): Promise<{ data: T; model: string; latencyMs: number }> {
  const model = getConfiguredModel();
  const run = async () => {
    const ai = getAiClient();
    const startedAt = Date.now();
    const interaction = await executeWithRetry(
      params.operationName,
      model,
      () =>
        ai.interactions.create({
          model,
          input: params.input,
          system_instruction: params.systemInstruction,
          store: false,
          generation_config: {
            thinking_level:
              params.thinkingLevel || (model === 'gemini-helium' ? 'low' : 'low'),
          },
          response_format: {
            type: 'text',
            mime_type: 'application/json',
            schema: params.schema,
          },
        }),
      { timeoutMs: params.timeoutMs ?? DEFAULT_TIMEOUT_MS }
    );

    const text = interaction.output_text;
    const data = extractJsonFromText<T>(text);
    const latencyMs = Date.now() - startedAt;
    console.log(`[Gemini] ${params.operationName} ok in ${latencyMs}ms (model=${model})`);
    return { data, model, latencyMs };
  };

  if (params.fingerprint) {
    return deduplicateInFlight(params.fingerprint, run);
  }
  return run();
}

export async function generatePlainText(params: {
  operationName: string;
  input: string;
  systemInstruction: string;
  thinkingLevel?: 'minimal' | 'low' | 'medium' | 'high';
  timeoutMs?: number;
}): Promise<{ text: string; model: string; latencyMs: number }> {
  const model = getConfiguredModel();
  const ai = getAiClient();
  const startedAt = Date.now();
  const interaction = await executeWithRetry(
    params.operationName,
    model,
    () =>
      ai.interactions.create({
        model,
        input: params.input,
        system_instruction: params.systemInstruction,
        store: false,
        generation_config: {
          thinking_level: params.thinkingLevel || 'low',
        },
      }),
    { timeoutMs: params.timeoutMs ?? DEFAULT_TIMEOUT_MS }
  );

  const latencyMs = Date.now() - startedAt;
  console.log(`[Gemini] ${params.operationName} ok in ${latencyMs}ms (model=${model})`);
  return {
    text: (interaction.output_text || '').trim(),
    model,
    latencyMs,
  };
}

// ----- Shared Normalization & Validation Helpers -----

export function normalizeChoiceAnswerIndex(ans: unknown): string {
  const s = String(ans ?? '0').trim().toUpperCase();
  if (s === 'A' || s === '0') return '0';
  if (s === 'B' || s === '1') return '1';
  if (s === 'C' || s === '2') return '2';
  if (s === 'D' || s === '3') return '3';
  const letterIdx = s.charCodeAt(0) - 65;
  if (letterIdx >= 0 && letterIdx <= 3) return String(letterIdx);
  return '0';
}

export function cleanOptionPrefix(opt: string): string {
  return opt.replace(/^[A-Da-d][.)\]:\s]+/, '').trim() || opt.trim();
}

export function normalizeCognitiveAndDifficulty(rawLevel: unknown): {
  cognitiveLevel: CognitiveLevel;
  difficulty: DifficultyLevel;
} {
  const levelStr = String(rawLevel || '').trim();
  const validLevels: CognitiveLevel[] = ['Nhận biết', 'Thông hiểu', 'Vận dụng', 'Vận dụng cao'];
  let cognitiveLevel: CognitiveLevel = 'Thông hiểu';

  if (validLevels.includes(levelStr as CognitiveLevel)) {
    cognitiveLevel = levelStr as CognitiveLevel;
  } else if (levelStr === 'Dễ') {
    cognitiveLevel = 'Nhận biết';
  } else if (levelStr === 'Khó') {
    cognitiveLevel = 'Vận dụng';
  }

  let difficulty: DifficultyLevel = 'Trung bình';
  if (cognitiveLevel === 'Nhận biết') difficulty = 'Dễ';
  else if (cognitiveLevel === 'Vận dụng' || cognitiveLevel === 'Vận dụng cao') difficulty = 'Khó';

  return { cognitiveLevel, difficulty };
}

export function distributePointsToTotal(
  items: Array<{ type: string }>,
  maxScore: number
): number[] {
  const safeMax = Number(maxScore) > 0 ? Number(maxScore) : 10;
  if (items.length === 0) return [];

  const isObj = (t: string) => t !== 'essay';
  const objCount = items.filter((i) => isObj(i.type)).length;
  const essCount = items.length - objCount;

  // Compute balanced points that sum strictly to safeMax
  let rawPoints: number[] = [];
  if (objCount === 0 || essCount === 0) {
    const base = Math.floor((safeMax / items.length) * 100) / 100;
    rawPoints = items.map(() => base);
  } else {
    let totalObj = Math.min(safeMax * 0.5, objCount * 0.5);
    if (safeMax <= 10 && objCount >= 4 && essCount >= 1) {
      totalObj = Number((safeMax * 0.5).toFixed(2));
    }
    const perObj = Math.floor((totalObj / objCount) * 100) / 100;
    const totalEss = Math.max(0, safeMax - perObj * objCount);
    const perEss = Math.floor((totalEss / essCount) * 100) / 100;
    rawPoints = items.map((i) => (isObj(i.type) ? perObj : perEss));
  }

  const currentSum = rawPoints.reduce((s, p) => s + p, 0);
  const diff = Number((safeMax - currentSum).toFixed(2));
  if (Math.abs(diff) > 0 && rawPoints.length > 0) {
    rawPoints[rawPoints.length - 1] = Number(
      Math.max(0.1, rawPoints[rawPoints.length - 1] + diff).toFixed(2)
    );
  }
  return rawPoints;
}
