import { Question, QuestionType, User } from '../types';

export interface LessonPlanResult {
  title: string;
  grade: string;
  duration: string;
  objectives: string[];
  materials: string[];
  activities: {
    phase: string;
    duration: string;
    teacherActivity: string;
    studentActivity: string;
  }[];
  assessment: string;
}

export interface GenerateQuestionsParams {
  sourceType: 'text' | 'file' | 'link' | 'image';
  content: string;
  fileName?: string;
  subject: string;
  gradeLevel: number;
  count: number;
  preferredType?: QuestionType | 'mixed';
  cognitiveLevel?: string;
}

export interface TopicGenerationSpec {
  id: string;
  title: string;
  content?: string;
  subject?: string;
  objectiveCount: number;
  essayCount: number;
}

export interface GenerateTopicQuestionsParams {
  subject: string;
  gradeLevel?: number;
  className?: string;
  title?: string;
  activityType?: 'homework' | 'exam';
  questionFormat?: 'mixed' | 'objective' | 'essay';
  durationMinutes?: number;
  maxScore?: number;
  difficultyFilter?: string;
  extraInstructions?: string;
  existingPrompts?: string[];
  topics: TopicGenerationSpec[];
}

export interface GeneratedQuestionWithPoints extends Question {
  points?: number;
}

export interface GenerateTopicQuestionsResponse {
  questions: GeneratedQuestionWithPoints[];
  model: string;
  latencyMs?: number;
  totalPoints?: number;
  maxScore?: number;
  warnings?: string[];
}

export interface GeminiStatusResponse {
  configured: boolean;
  model: string;
  modelSource: 'env' | 'models_api' | 'default';
  explicitModel: string | null;
  defaultModel: string;
  invalidModelEnvIgnored?: boolean;
}

export interface GeminiConnectionTestResponse {
  ok: boolean;
  configured: boolean;
  model: string;
  modelSource: 'env' | 'models_api' | 'default';
  latencyMs: number;
  responsePreview?: string;
  availableFreeModels: string[];
  errorCode?: string;
  errorStatus?: number;
  error?: string;
  checkedAt: string;
}

export class AiServiceError extends Error {
  status: number;
  code?: string;
  model?: string;

  constructor(message: string, status = 500, code?: string, model?: string) {
    super(message);
    this.name = 'AiServiceError';
    this.status = status;
    this.code = code;
    this.model = model;
  }
}

async function postJson<T>(url: string, body: unknown, extraHeaders?: Record<string, string>): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(extraHeaders || {}),
      },
      body: JSON.stringify(body),
    });
  } catch {
    throw new AiServiceError(
      'Không thể kết nối tới máy chủ Smart Class. Vui lòng kiểm tra kết nối mạng và thử lại.',
      0,
      'NETWORK_ERROR'
    );
  }

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const errMsg =
      typeof data?.error === 'string' && data.error.trim()
        ? data.error
        : `Yêu cầu Gemini AI thất bại (mã HTTP ${response.status}).`;
    throw new AiServiceError(errMsg, response.status, data?.code, data?.model);
  }
  return data as T;
}

async function obtainAdminBearerToken(user: User | null): Promise<string> {
  if (!user) {
    throw new AiServiceError('Vui lòng đăng nhập tài khoản Quản trị viên (Admin).', 401);
  }
  const resp = await fetch('/api/auth/session', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      userId: user.id,
      email: user.email,
      name: user.name,
    }),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data?.token) {
    throw new AiServiceError(
      data?.error || 'Không thể xác thực phiên quản trị viên với máy chủ.',
      resp.status
    );
  }
  return String(data.token);
}

export const AiService = {
  // Fetch public non-secret Gemini configuration status (active model & whether key is configured)
  async getStatus(): Promise<GeminiStatusResponse> {
    const response = await fetch('/api/gemini/status');
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new AiServiceError('Không thể đọc trạng thái cấu hình Gemini AI.', response.status);
    }
    return data as GeminiStatusResponse;
  },

  // Real Admin-only Gemini connection test (Models API + minimal Interactions probe)
  async testConnection(user: User | null): Promise<GeminiConnectionTestResponse> {
    const token = await obtainAdminBearerToken(user);
    const response = await fetch('/api/gemini/test-connection', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
    });
    const data = (await response.json().catch(() => ({}))) as Partial<GeminiConnectionTestResponse> & {
      error?: string;
    };
    if (typeof data.ok === 'boolean') {
      return data as GeminiConnectionTestResponse;
    }
    throw new AiServiceError(
      data?.error || `Kiểm tra kết nối thất bại (HTTP ${response.status}).`,
      response.status
    );
  },

  // Real server-side proportional multi-topic question generator (returns questions + active model + warnings)
  async generateTopicQuestionsDetailed(
    params: GenerateTopicQuestionsParams
  ): Promise<GenerateTopicQuestionsResponse> {
    const data = await postJson<GenerateTopicQuestionsResponse>(
      '/api/gemini/generate-topic-questions',
      params
    );
    return {
      questions: Array.isArray(data.questions) ? data.questions : [],
      model: data.model || 'gemini-helium',
      latencyMs: data.latencyMs,
      totalPoints: data.totalPoints,
      maxScore: data.maxScore,
      warnings: Array.isArray(data.warnings) ? data.warnings : [],
    };
  },

  // Backward-compatible wrapper returning questions array directly
  async generateTopicQuestions(params: GenerateTopicQuestionsParams): Promise<Question[]> {
    const res = await this.generateTopicQuestionsDetailed(params);
    return res.questions;
  },

  // Advanced AI Question Generator via Express /api/gemini/generate-questions
  async generateQuestionsAdvanced(params: GenerateQuestionsParams): Promise<Question[]> {
    const data = await postJson<{ questions: Question[] }>(
      '/api/gemini/generate-questions',
      params
    );
    return Array.isArray(data.questions) ? data.questions : [];
  },

  // Simple Quiz Question Generator
  async generateQuestions(
    topic: string,
    grade: number,
    count: number = 3,
    subject: string = 'Toán học'
  ): Promise<Question[]> {
    return this.generateQuestionsAdvanced({
      sourceType: 'text',
      content: topic,
      subject,
      gradeLevel: grade,
      count,
      preferredType: 'single_choice',
    });
  },

  // Generate Lesson Plan (Giáo án 5512)
  async generateLessonPlan(topic: string, grade: string): Promise<LessonPlanResult> {
    const data = await postJson<{ plan: LessonPlanResult }>('/api/gemini/lesson-plan', {
      topic,
      grade,
    });
    return data.plan;
  },

  // Suggest Student Comments
  async suggestComment(
    studentName: string,
    gpa: number,
    attendanceRate: number,
    conduct: string
  ): Promise<string> {
    const data = await postJson<{ comment: string }>('/api/gemini/suggest-comment', {
      studentName,
      gpa,
      attendanceRate,
      conduct,
    });
    return data.comment || '';
  },
};
