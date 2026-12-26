import 'dotenv/config';
import dns from 'node:dns';
import http from 'node:http';
import express from 'express';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { createAssignmentsRouter } from './server/assignmentsRouter';
import {
  loadAssignmentsDb,
  resetAssignmentsDbCache,
  verifySessionToken,
} from './server/assignmentsDb';
import { runSeedDemoSubmissionFiles } from './server/seedDemoSubmissionFiles';
import {
  classifyGeminiError,
  cleanOptionPrefix,
  distributePointsToTotal,
  generatePlainText,
  generateStructuredJson,
  getConfiguredModel,
  getGeminiStatus,
  isApiKeyConfigured,
  normalizeChoiceAnswerIndex,
  normalizeCognitiveAndDifficulty,
  redactSecrets,
  testGeminiConnection,
} from './server/geminiService';
import { verifyMathQuestionAnswer } from './src/utils/mathVerification';

dns.setDefaultResultOrder('ipv4first');

const PORT = Number(process.env.PORT) || 3000;

interface TopicRequestInput {
  id: string;
  title: string;
  content?: string;
  subject?: string;
  objectiveCount: number;
  essayCount: number;
}

function sendGeminiError(res: express.Response, err: unknown, fallbackContext: string) {
  const classified = classifyGeminiError(err);
  console.error(
    `[Gemini] ${fallbackContext} error (code=${classified.code}, status=${classified.status}, model=${classified.model}): ${redactSecrets(
      classified.message
    )}`
  );
  res.status(classified.status).json({
    error: classified.message,
    code: classified.code,
    model: classified.model,
    upstreamStatus: classified.upstreamStatus,
  });
}

function requireAdminForGeminiTest(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  const authHeader = req.headers.authorization || '';
  const token = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
  if (!token) {
    res.status(401).json({
      error: 'Phiên đăng nhập quản trị chưa được xác thực. Vui lòng đăng nhập tài khoản Admin.',
    });
    return;
  }
  const db = loadAssignmentsDb();
  const user = verifySessionToken(token, db.users);
  if (!user) {
    res.status(401).json({
      error: 'Phiên đăng nhập không hợp lệ hoặc đã hết hạn.',
    });
    return;
  }
  if (user.role !== 'ADMIN') {
    res.status(403).json({
      error: 'Chỉ Quản trị viên (Admin) mới có quyền chạy kiểm tra kết nối Gemini API.',
    });
    return;
  }
  next();
}

function normalizePromptKey(prompt: string): string {
  return prompt
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .replace(/[^\p{L}\p{N}]+/gu, '')
    .trim();
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '4mb' }));
  app.use('/api', createAssignmentsRouter());

  // Health check endpoint (never exposes secret values)
  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      model: getConfiguredModel(),
      configured: isApiKeyConfigured(),
    });
  });

  // Public non-secret Gemini configuration status
  app.get('/api/gemini/status', (_req, res) => {
    res.json(getGeminiStatus());
  });

  // Admin-only real Gemini API connection test (Models API + minimal Interactions probe)
  app.post('/api/gemini/test-connection', requireAdminForGeminiTest, async (_req, res) => {
    try {
      const result = await testGeminiConnection();
      res.status(result.ok ? 200 : result.errorStatus || 502).json(result);
    } catch (err) {
      sendGeminiError(res, err, 'test-connection');
    }
  });

  // Proportional multi-topic question generator (shared GeminiService via Interactions API)
  app.post('/api/gemini/generate-topic-questions', async (req, res) => {
    try {
      const {
        subject = 'Toán học',
        gradeLevel = 6,
        className = '',
        title = '',
        activityType = 'homework',
        questionFormat = 'mixed',
        durationMinutes,
        maxScore = 10,
        difficultyFilter = 'all',
        extraInstructions = '',
        existingPrompts = [],
        topics = [],
      } = (req.body || {}) as {
        subject?: string;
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
        topics?: TopicRequestInput[];
      };

      if (!Array.isArray(topics) || topics.length === 0) {
        res.status(400).json({ error: 'Vui lòng cung cấp ít nhất một chủ đề bài học.' });
        return;
      }

      const activeRequests = topics
        .map((t) => ({
          id: String(t.id || '').trim(),
          title: String(t.title || '').trim(),
          content: t.content ? String(t.content).trim() : '',
          subject: t.subject ? String(t.subject).trim() : subject,
          objectiveCount: Math.max(0, Math.min(20, Math.floor(Number(t.objectiveCount) || 0))),
          essayCount: Math.max(0, Math.min(10, Math.floor(Number(t.essayCount) || 0))),
        }))
        .filter((t) => t.id && t.title && (t.objectiveCount > 0 || t.essayCount > 0));

      if (activeRequests.length === 0) {
        res.json({ questions: [], model: getConfiguredModel(), warnings: [], totalPoints: 0 });
        return;
      }

      const totalObjective = activeRequests.reduce((s, t) => s + t.objectiveCount, 0);
      const totalEssay = activeRequests.reduce((s, t) => s + t.essayCount, 0);
      const totalRequested = totalObjective + totalEssay;
      if (totalRequested > 30) {
        res.status(400).json({
          error: 'Tổng số câu hỏi mỗi lần tạo tối đa 30 câu để đảm bảo chất lượng và tránh quá thời gian phản hồi.',
        });
        return;
      }

      const safeMaxScore = Math.max(1, Math.min(100, Number(maxScore) || 10));

      const topicSpecsText = activeRequests
        .map(
          (t, idx) =>
            `${idx + 1}. topicId="${t.id}" | Tên chủ đề: "${t.title}" | Nội dung trọng tâm: "${
              t.content || t.title
            }" -> CẦN TẠO CHÍNH XÁC: ${t.objectiveCount} câu trắc nghiệm (type="single_choice") và ${
              t.essayCount
            } câu tự luận (type="essay").`
        )
        .join('\n');

      const cognitiveDirective =
        difficultyFilter && difficultyFilter !== 'all'
          ? `Ưu tiên mức độ nhận thức: "${difficultyFilter}" (ánh xạ: Dễ -> Nhận biết, Trung bình -> Thông hiểu, Khó -> Vận dụng / Vận dụng cao).`
          : 'Phân bổ hợp lý các mức độ nhận thức: Nhận biết, Thông hiểu, Vận dụng.';

      const teacherNote = extraInstructions.trim()
        ? `Yêu cầu bổ sung của giáo viên: "${extraInstructions.trim().slice(0, 1000)}"`
        : '';

      const activityLabel = activityType === 'exam' ? 'Bài kiểm tra' : 'Bài tập về nhà';
      const formatLabel =
        questionFormat === 'objective'
          ? 'Chỉ trắc nghiệm'
          : questionFormat === 'essay'
          ? 'Chỉ tự luận'
          : 'Kết hợp trắc nghiệm & tự luận';

      const strictTypeOnlyDirective =
        totalObjective === 0 && totalEssay > 0
          ? `QUY ĐỊNH ĐẶC BIỆT: TUYỆT ĐỐI KHÔNG tạo bất kỳ câu trắc nghiệm (single_choice) nào! Toàn bộ ${totalEssay} câu hỏi trả về PHẢI là tự luận (type="essay").`
          : totalEssay === 0 && totalObjective > 0
          ? `QUY ĐỊNH ĐẶC BIỆT: TUYỆT ĐỐI KHÔNG tạo bất kỳ câu tự luận (essay) nào! Toàn bộ ${totalObjective} câu hỏi trả về PHẢI là trắc nghiệm (type="single_choice").`
          : '';

      const avoidDupDirective =
        Array.isArray(existingPrompts) && existingPrompts.length > 0
          ? `Tránh trùng lặp với các câu hỏi đã có trong ngân hàng (tóm tắt tối đa 10 câu): ${existingPrompts
              .slice(0, 10)
              .map((p) => `"${String(p).slice(0, 100)}"`)
              .join('; ')}`
          : '';

      const prompt = `Hãy biên soạn đề ${activityLabel} (${formatLabel}) cho:
- Môn học: "${subject}" (Khối ${gradeLevel}${className ? `, lớp ${className}` : ''}, chương trình GDPT 2018 Việt Nam)
${title.trim() ? `- Tiêu đề bài tập: "${title.trim()}"\n` : ''}${
        durationMinutes ? `- Thời gian làm bài: ${durationMinutes} phút\n` : ''
      }- Tổng thang điểm: ${safeMaxScore} điểm
- Tổng số câu cần tạo: CHÍNH XÁC ${totalObjective} câu trắc nghiệm + ${totalEssay} câu tự luận = ${totalRequested} câu.
${strictTypeOnlyDirective ? `\n${strictTypeOnlyDirective}\n` : ''}
Phân bổ theo chủ đề:
${topicSpecsText}

${cognitiveDirective}
${teacherNote}
${avoidDupDirective}

Quy định bắt buộc:
1. Mỗi câu hỏi phải bám sát nội dung trọng tâm của đúng chủ đề được phân công, KHÔNG tạo câu hỏi ngoài chủ đề, KHÔNG trùng lặp câu hỏi.
2. Kiểm tra lại toàn bộ phép tính toán học/khoa học để đảm bảo đáp án đúng chính xác 100%.
3. Công thức toán học (nếu có, như phân số, hỗn số, lũy thừa, căn thức, biểu thức, góc, hình học) viết chuẩn LaTeX nằm trong cặp dấu $...$ (ví dụ: $\\frac{2}{3} \\times \\frac{5}{4} = \\frac{5}{6}$, $2\\frac{1}{3}$, $\\widehat{ABC} = 90^\\circ$), áp dụng đồng bộ trong prompt, options, correctAnswer và explanation.
4. Với câu trắc nghiệm ("single_choice"):
   - "options": mảng đúng 4 phương án rõ ràng bằng tiếng Việt (KHÔNG ghi tiền tố A./B./C./D. trong từng phương án).
   - "correctAnswer": một ký tự in hoa "A", "B", "C" hoặc "D".
   - "explanation": lời giải chi tiết giải thích vì sao đáp án đúng.
   - "solutionSteps": mảng ngắn gọn các bước giải (có thể rỗng []).
5. Với câu tự luận ("essay"):
   - "options": mảng rỗng [].
   - "correctAnswer": đáp án / kết quả cuối cùng chuẩn xác, ngắn gọn (nếu là công thức/phân số hãy bọc trong $...$).
   - "explanation": hướng dẫn giải và thang điểm chi tiết.
   - "solutionSteps": mảng từng bước giải rõ ràng (ít nhất 2 bước).
6. Trường "topicId" PHẢI khớp chính xác với topicId ở danh sách phân bổ trên.`;

      const schema = {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            topicId: { type: 'string', description: 'Exact topicId from specification.' },
            topicTitle: { type: 'string', description: 'Topic title.' },
            type: { type: 'string', description: 'Either "single_choice" or "essay".' },
            prompt: { type: 'string', description: 'Full question text in Vietnamese with LaTeX $...$ for math.' },
            options: {
              type: 'array',
              items: { type: 'string' },
              description: 'Exactly 4 options for single_choice, or [] for essay.',
            },
            correctAnswer: {
              type: 'string',
              description: 'For single_choice: A, B, C, or D. For essay: final concise answer.',
            },
            explanation: {
              type: 'string',
              description: 'Detailed solution or grading rubric in Vietnamese.',
            },
            solutionSteps: {
              type: 'array',
              items: { type: 'string' },
              description: 'Step-by-step solution array (especially for essay questions).',
            },
            cognitiveLevel: {
              type: 'string',
              description: 'One of: Nhận biết, Thông hiểu, Vận dụng, Vận dụng cao.',
            },
          },
          required: [
            'topicId',
            'topicTitle',
            'type',
            'prompt',
            'options',
            'correctAnswer',
            'explanation',
            'cognitiveLevel',
          ],
        },
      };

      const fingerprint = `topic:${subject}:${gradeLevel}:${totalObjective}:${totalEssay}:${title}:${extraInstructions.slice(
        0,
        120
      )}:${activeRequests.map((t) => `${t.id}=${t.objectiveCount}/${t.essayCount}`).join(',')}`;

      const { data: parsed, model, latencyMs } = await generateStructuredJson<unknown[]>({
        operationName: 'generate-topic-questions',
        input: prompt,
        systemInstruction:
          'Bạn là chuyên gia giáo dục Việt Nam biên soạn đề kiểm tra/bài tập chuẩn GDPT 2018. Luôn kiểm tra kỹ phép tính và trả về JSON hợp lệ theo schema.',
        schema,
        thinkingLevel: 'low',
        timeoutMs: 55_000,
        fingerprint,
      });

      const list = Array.isArray(parsed) ? parsed : [];
      const now = Date.now();
      const validTopicIds = new Set(activeRequests.map((t) => t.id));
      const seenPrompts = new Set<string>(
        Array.isArray(existingPrompts)
          ? existingPrompts.map((p) => normalizePromptKey(String(p || ''))).filter(Boolean)
          : []
      );
      const warnings: string[] = [];
      let duplicatesRemoved = 0;

      const parsedItems = list
        .map((item: unknown, idx: number) => {
          const rec = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
          const rawTopicId = String(rec.topicId || '').trim();
          const rawTopicTitle = String(rec.topicTitle || '').trim().toLowerCase();
          const matchedTopic =
            activeRequests.find((t) => t.id === rawTopicId) ||
            activeRequests.find((t) => rawTopicTitle && t.title.toLowerCase() === rawTopicTitle) ||
            activeRequests[idx % activeRequests.length];

          const qType: 'single_choice' | 'essay' =
            rec.type === 'essay' ? 'essay' : 'single_choice';
          const promptText = String(rec.prompt || '').trim();
          if (!promptText) return null;

          const pKey = normalizePromptKey(promptText);
          if (seenPrompts.has(pKey)) {
            duplicatesRemoved++;
            return null;
          }
          seenPrompts.add(pKey);

          const rawOptions = Array.isArray(rec.options)
            ? rec.options.map((o) => cleanOptionPrefix(String(o))).filter(Boolean)
            : [];
          const options =
            qType === 'single_choice'
              ? rawOptions.length >= 4
                ? rawOptions.slice(0, 4)
                : [...rawOptions, ...['Phương án A', 'Phương án B', 'Phương án C', 'Phương án D']].slice(0, 4)
              : undefined;

          if (qType === 'single_choice' && rawOptions.length < 4) {
            warnings.push(`Câu "${promptText.slice(0, 40)}..." thiếu đủ 4 phương án, cần giáo viên kiểm tra.`);
          }

          const { cognitiveLevel, difficulty } = normalizeCognitiveAndDifficulty(rec.cognitiveLevel);
          const rawAns = String(rec.correctAnswer || '').trim();
          if (!rawAns) {
            warnings.push(`Câu "${promptText.slice(0, 40)}..." thiếu đáp án chuẩn, cần rà soát.`);
          }
          const correctAnswer =
            qType === 'single_choice'
              ? normalizeChoiceAnswerIndex(rawAns || 'A')
              : rawAns || 'Xem hướng dẫn chấm';

          // Cross-check AI math answers using exact Rational/Euclidean GCD engine
          const answerTextToVerify =
            qType === 'single_choice' && options
              ? options[Number(correctAnswer)] ?? ''
              : String(correctAnswer);
          const mathCheck = verifyMathQuestionAnswer(promptText, answerTextToVerify);
          if (mathCheck.checked && (mathCheck.hasZeroDenominator || mathCheck.isCorrect === false)) {
            warnings.push(
              `[Kiểm tra toán học] Câu "${promptText.slice(0, 45)}...": ${
                mathCheck.message || 'Cần giáo viên đối chiếu lại đáp án.'
              }`
            );
          }

          const rawSteps = Array.isArray(rec.solutionSteps)
            ? rec.solutionSteps.map((s) => String(s || '').trim()).filter(Boolean)
            : [];
          const baseExplanation = String(rec.explanation || '').trim();
          const explanation =
            rawSteps.length > 0 && !baseExplanation.includes(rawSteps[0])
              ? `${baseExplanation ? baseExplanation + '\n' : ''}Các bước giải:\n${rawSteps
                  .map((s, si) => `Bước ${si + 1}: ${s}`)
                  .join('\n')}`
              : baseExplanation || 'Cần giáo viên bổ sung hướng dẫn giải.';

          return {
            rawId: validTopicIds.has(rawTopicId) ? rawTopicId : matchedTopic.id,
            qType,
            promptText,
            options,
            correctAnswer,
            explanation,
            solutionSteps: rawSteps,
            difficulty,
            cognitiveLevel,
          };
        })
        .filter((x): x is NonNullable<typeof x> => x !== null);

      // Strictly enforce per-topic objectiveCount and essayCount quotas
      const usedIndices = new Set<number>();
      const finalQuestions: Array<Record<string, unknown>> = [];

      const takeForTopic = (
        topic: TopicRequestInput,
        targetType: 'single_choice' | 'essay',
        quota: number
      ) => {
        if (quota <= 0) return;
        let taken = 0;

        for (const exactOnly of [true, false]) {
          for (let i = 0; i < parsedItems.length && taken < quota; i++) {
            if (usedIndices.has(i)) continue;
            const item = parsedItems[i];
            if (item.qType !== targetType) continue;
            if (exactOnly && item.rawId !== topic.id) continue;

            usedIndices.add(i);
            finalQuestions.push({
              id: `q-ai-${now}-${finalQuestions.length}`,
              subject: topic.subject || subject,
              gradeLevel: Number(gradeLevel) || 6,
              topic: topic.title,
              topicId: topic.id,
              type: item.qType,
              prompt: item.promptText,
              options: item.options,
              correctAnswer: item.correctAnswer,
              explanation: item.explanation,
              difficulty: item.difficulty,
              cognitiveLevel: item.cognitiveLevel,
              tags: ['Gemini AI', model, topic.subject || subject],
              sourceCitation: `Biên soạn bởi Gemini AI (${model}) theo chủ đề "${topic.title}"`,
              status: 'pending',
              needsTeacherReview: true,
            });
            taken++;
          }
        }
      };

      for (const t of activeRequests) {
        takeForTopic(t, 'single_choice', t.objectiveCount);
      }
      for (const t of activeRequests) {
        takeForTopic(t, 'essay', t.essayCount);
      }

      if (duplicatesRemoved > 0) {
        warnings.push(`Đã loại bỏ ${duplicatesRemoved} câu hỏi trùng lặp từ phản hồi AI.`);
      }

      const generatedObjCount = finalQuestions.filter((q) => q.type === 'single_choice').length;
      const generatedEssCount = finalQuestions.filter((q) => q.type === 'essay').length;
      if (generatedObjCount < totalObjective || generatedEssCount < totalEssay) {
        warnings.push(
          `AI trả về ${generatedObjCount}/${totalObjective} câu trắc nghiệm và ${generatedEssCount}/${totalEssay} câu tự luận. Vui lòng rà soát hoặc bấm tạo lại nếu cần bổ sung.`
        );
      }

      // Compute normalized points summing strictly to maxScore
      const pointList = distributePointsToTotal(
        finalQuestions.map((q) => ({ type: String(q.type) })),
        safeMaxScore
      );
      const totalPoints = Number(pointList.reduce((s, p) => s + p, 0).toFixed(2));
      const questionsWithPoints = finalQuestions.map((q, i) => ({
        ...q,
        points: pointList[i] ?? 0,
      }));

      res.json({
        questions: questionsWithPoints,
        model,
        latencyMs,
        totalPoints,
        maxScore: safeMaxScore,
        requestedObjective: totalObjective,
        requestedEssay: totalEssay,
        generatedObjective: generatedObjCount,
        generatedEssay: generatedEssCount,
        warnings,
      });
    } catch (err) {
      sendGeminiError(res, err, 'generate-topic-questions');
    }
  });

  // General AI Question Bank generator (shared GeminiService via Interactions API)
  app.post('/api/gemini/generate-questions', async (req, res) => {
    try {
      const {
        sourceType = 'text',
        content = '',
        fileName,
        subject = 'Toán học',
        gradeLevel = 6,
        count = 5,
        preferredType = 'mixed',
        cognitiveLevel,
      } = (req.body || {}) as {
        sourceType?: string;
        content?: string;
        fileName?: string;
        subject?: string;
        gradeLevel?: number;
        count?: number;
        preferredType?: string;
        cognitiveLevel?: string;
      };

      const safeCount = Math.min(Math.max(Number(count) || 3, 1), 20);
      const typeDirective =
        preferredType === 'mixed'
          ? 'Đa dạng hóa câu hỏi (ưu tiên single_choice, multiple_choice, true_false, fill_blank, short_answer, essay).'
          : `Tất cả câu hỏi phải có type="${preferredType}".`;

      const levelDirective = cognitiveLevel
        ? `Mức độ nhận thức trọng tâm: ${cognitiveLevel}.`
        : 'Phân bổ đều các mức độ Nhận biết, Thông hiểu, Vận dụng.';

      const prompt = `Tạo chính xác ${safeCount} câu hỏi môn "${subject}" Khối ${gradeLevel} dựa trên nguồn (${sourceType}${
        fileName ? `, tệp "${fileName}"` : ''
      }):
"""
${String(content || `${subject} Khối ${gradeLevel}`).slice(0, 4000)}
"""

${typeDirective}
${levelDirective}

Quy định:
- Nếu type là single_choice, multiple_choice, true_false, hoặc ordering: cung cấp mảng "options" có 4 phương án rõ ràng. Với single_choice: correctAnswer là "0", "1", "2", hoặc "3" (chỉ số 0-based). Với multiple_choice / true_false: các chỉ số cách nhau bởi dấu phẩy, ví dụ "0, 2".
- Nếu type là fill_blank, short_answer, hoặc essay: "options" là mảng rỗng [], "correctAnswer" là đáp án chuẩn.
- Công thức toán học (nếu có) dùng LaTeX chuẩn trong cặp dấu $...$ ở cả prompt, options, correctAnswer và explanation.
- Toàn bộ bằng tiếng Việt chuẩn sư phạm (trừ môn Tiếng Anh có thể viết đề tiếng Anh và giải thích tiếng Việt).`;

      const schema = {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            type: { type: 'string' },
            topic: { type: 'string' },
            prompt: { type: 'string' },
            options: {
              type: 'array',
              items: { type: 'string' },
            },
            correctAnswer: { type: 'string' },
            explanation: { type: 'string' },
            cognitiveLevel: { type: 'string' },
          },
          required: [
            'type',
            'topic',
            'prompt',
            'options',
            'correctAnswer',
            'explanation',
            'cognitiveLevel',
          ],
        },
      };

      const { data: parsed, model, latencyMs } = await generateStructuredJson<unknown[]>({
        operationName: 'generate-questions',
        input: prompt,
        systemInstruction:
          'Bạn là trợ lý biên soạn ngân hàng câu hỏi Smart Class theo chuẩn GDPT 2018 Việt Nam. Luôn trả về JSON đúng schema.',
        schema,
        thinkingLevel: 'low',
      });

      const list = Array.isArray(parsed) ? parsed : [];
      const now = Date.now();
      const allowedTypes = [
        'single_choice',
        'multiple_choice',
        'true_false',
        'ordering',
        'fill_blank',
        'short_answer',
        'essay',
        'passage',
      ];

      const seenPrompts = new Set<string>();
      const questions = list
        .slice(0, safeCount)
        .map((item: unknown, i: number) => {
          const rec = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
          const promptText = String(rec.prompt || '').trim();
          if (!promptText) return null;
          const pKey = normalizePromptKey(promptText);
          if (seenPrompts.has(pKey)) return null;
          seenPrompts.add(pKey);

          const qType = allowedTypes.includes(String(rec.type))
            ? String(rec.type)
            : preferredType !== 'mixed'
            ? preferredType
            : 'single_choice';
          const needsOptions = ['single_choice', 'multiple_choice', 'true_false', 'ordering'].includes(qType);
          const rawOptions = Array.isArray(rec.options)
            ? rec.options.map((o) => cleanOptionPrefix(String(o))).filter(Boolean)
            : [];
          const options = needsOptions
            ? rawOptions.length >= 2
              ? rawOptions.slice(0, 4)
              : ['Phương án A', 'Phương án B', 'Phương án C', 'Phương án D']
            : undefined;
          const { cognitiveLevel: safeCog, difficulty } = normalizeCognitiveAndDifficulty(rec.cognitiveLevel);
          const rawCorrect = String(rec.correctAnswer ?? (needsOptions ? '0' : 'Đáp án mẫu'));
          const correctAnswer =
            qType === 'single_choice' ? normalizeChoiceAnswerIndex(rawCorrect) : rawCorrect;

          const mathCheckTarget =
            qType === 'single_choice' && options
              ? options[Number(correctAnswer)] ?? ''
              : String(correctAnswer);
          const mathCheck = verifyMathQuestionAnswer(promptText, mathCheckTarget);
          const mathWarning =
            mathCheck.checked && (mathCheck.hasZeroDenominator || mathCheck.isCorrect === false)
              ? mathCheck.message || 'Cần giáo viên đối chiếu lại đáp án toán học.'
              : undefined;

          return {
            id: `ai-${sourceType}-${now}-${i + 1}`,
            subject,
            gradeLevel: Number(gradeLevel) || 6,
            topic: String(rec.topic || content || `Chủ đề ${subject}`).slice(0, 60),
            type: qType,
            prompt: promptText,
            options,
            correctAnswer,
            explanation: mathWarning
              ? `${String(rec.explanation || '').trim()}\n[Cảnh báo kiểm tra tự động]: ${mathWarning}`.trim()
              : String(rec.explanation || '').trim(),
            difficulty,
            cognitiveLevel: safeCog,
            tags: [subject, `Khối ${gradeLevel}`, 'Gemini AI', model],
            sourceCitation:
              sourceType === 'file'
                ? `Trích xuất bởi Gemini AI (${model}) từ tệp "${fileName || 'tai-lieu'}"`
                : `Biên soạn bởi Gemini AI (${model})`,
            needsTeacherReview: true,
          };
        })
        .filter((x): x is NonNullable<typeof x> => x !== null);

      const warnings = questions
        .filter((q) => q.explanation.includes('[Cảnh báo kiểm tra tự động]:'))
        .map((q) => `Câu "${q.prompt.slice(0, 45)}..." cần đối chiếu đáp án toán học.`);

      res.json({ questions, model, latencyMs, warnings });
    } catch (err) {
      sendGeminiError(res, err, 'generate-questions');
    }
  });

  // Lesson plan generator (Công văn 5512)
  app.post('/api/gemini/lesson-plan', async (req, res) => {
    try {
      const { topic = 'Bài học mới', grade = '6' } = (req.body || {}) as {
        topic?: string;
        grade?: string;
      };

      const schema = {
        type: 'object',
        properties: {
          title: { type: 'string' },
          grade: { type: 'string' },
          duration: { type: 'string' },
          objectives: { type: 'array', items: { type: 'string' } },
          materials: { type: 'array', items: { type: 'string' } },
          activities: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                phase: { type: 'string' },
                duration: { type: 'string' },
                teacherActivity: { type: 'string' },
                studentActivity: { type: 'string' },
              },
              required: ['phase', 'duration', 'teacherActivity', 'studentActivity'],
            },
          },
          assessment: { type: 'string' },
        },
        required: ['title', 'grade', 'duration', 'objectives', 'materials', 'activities', 'assessment'],
      };

      const { data: plan, model } = await generateStructuredJson<Record<string, unknown>>({
        operationName: 'lesson-plan',
        input: `Soạn Kế hoạch bài dạy (Giáo án chuẩn Công văn 5512) cho chủ đề "${topic}", Khối ${grade}, thời lượng 45 phút (1 tiết). Viết hoàn toàn bằng tiếng Việt, thực tế, dễ áp dụng trên lớp với 4 hoạt động: Khởi động, Hình thành kiến thức, Luyện tập, Vận dụng.`,
        systemInstruction:
          'Bạn là chuyên gia sư phạm Việt Nam am hiểu sâu sắc Công văn 5512 và chương trình GDPT 2018.',
        schema,
        thinkingLevel: 'low',
      });

      res.json({ plan, model });
    } catch (err) {
      sendGeminiError(res, err, 'lesson-plan');
    }
  });

  // Student comment suggester
  app.post('/api/gemini/suggest-comment', async (req, res) => {
    try {
      const { studentName, gpa, attendanceRate, conduct } = (req.body || {}) as {
        studentName: string;
        gpa: number;
        attendanceRate: number;
        conduct: string;
      };

      const { text: comment, model } = await generatePlainText({
        operationName: 'suggest-comment',
        input: `Viết 1 đoạn nhận xét học bạ ngắn gọn, tích cực, mang tính xây dựng (2-3 câu, tiếng Việt) cho học sinh "${studentName}" có Điểm TB: ${gpa}/10, Tỷ lệ chuyên cần: ${attendanceRate}%, Hạnh kiểm: ${conduct}. Chỉ trả về nội dung nhận xét, không thêm tiêu đề.`,
        systemInstruction:
          'Bạn là giáo viên chủ nhiệm tận tâm, ngôn từ chuẩn mực, khích lệ học sinh và phối hợp phụ huynh.',
        thinkingLevel: 'low',
      });

      res.json({ comment, model });
    } catch (err) {
      sendGeminiError(res, err, 'suggest-comment');
    }
  });

  const httpServer = http.createServer(app);

  // Mount Vite middleware in dev, or static files in production
  if (process.env.NODE_ENV !== 'production') {
    const hmrEnabled = process.env.DISABLE_HMR !== 'true';
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: hmrEnabled
          ? {
              server: httpServer,
              overlay: false,
            }
          : false,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);

    httpServer.on('clientError', (_err, socket) => {
      if (socket.writable) {
        socket.end('HTTP/1.1 400 Bad Request\r\n\r\n');
      }
    });
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(
      `Smart Class server listening on http://0.0.0.0:${PORT} (Gemini model: ${getConfiguredModel()})`
    );
    // Ensure demo submission files exist in the background without delaying port binding
    void (async () => {
      try {
        loadAssignmentsDb();
        const seedRes = await runSeedDemoSubmissionFiles();
        if (seedRes.createdCount > 0 || seedRes.updatedCount > 0) {
          resetAssignmentsDbCache();
          loadAssignmentsDb();
          console.log(
            `[DemoFiles] Ensured demo submission files: created=${seedRes.createdCount}, updated=${seedRes.updatedCount}`
          );
        }
      } catch (err) {
        console.warn('[DemoFiles] Startup demo file check skipped:', err);
      }
    })();
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
