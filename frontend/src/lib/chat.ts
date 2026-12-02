import type { UploadedPaper } from './auth';

export type Citation = {
  marker: number;
  // null for a "summary" citation ([P#]), which points at the app's summary of
  // the paper rather than a stored chunk.
  chunk_id: number | null;
  paper_id: number;
  paper_title: string;
  page_start: number;
  page_end: number;
  snippet: string;
  // Phase 23: "passage" = [S#] (a chunk of the paper), "summary" = [P#] (the
  // app's structured summary). Absent on answers written before Phase 23.
  kind?: 'passage' | 'summary';
  section_index?: number | null;
};

export type ChatMessage = {
  id: number;
  session_id: number;
  message_index: number;
  role: 'user' | 'assistant';
  content: string;
  citations: Citation[] | null;
  created_at: string;
  // Set only when the turn was sent with a `lang` and translation succeeded —
  // citations still refer to (and were extracted from) the English `content`.
  translated_content: string | null;
  // Phase 23, assistant answers only (null otherwise): the kind of question,
  // whether general background outside the paper was added (labelled in the
  // text), and 2-3 follow-up questions to offer.
  intent?: string | null;
  used_general_knowledge?: boolean | null;
  suggested_questions?: string[] | null;
};

export type ChatSession = {
  id: number;
  user_id: number;
  paper_id: number | null;
  title: string;
  status: string;
  created_at: string;
  updated_at: string;
  last_message_at: string | null;
  papers: UploadedPaper[];
};

export type ChatSessionWithMessages = ChatSession & {
  messages: ChatMessage[];
};

export type ChatTurnResponse = {
  session_id: number;
  user_message: ChatMessage;
  assistant_message: ChatMessage;
};

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api/v1';

async function requestJson<T>(path: string, token: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${apiBaseUrl}${path}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
      ...(options?.headers ?? {}),
    },
  });

  if (!response.ok) {
    const errorBody = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(errorBody?.detail ?? `Request failed with status ${response.status}`);
  }

  return response.json() as Promise<T>;
}

// `limit` (optional): only the most recent sessions — the paper page needs just
// the latest one (the full list can be tens of MB for a busy account).
export async function listChatSessionsApi(token: string, paperId: number | string, limit?: number): Promise<ChatSession[]> {
  return requestJson<ChatSession[]>(`/papers/${paperId}/chat${limit ? `?limit=${limit}` : ''}`, token);
}

export async function getChatSessionApi(
  token: string,
  paperId: number | string,
  sessionId: number,
): Promise<ChatSessionWithMessages> {
  return requestJson<ChatSessionWithMessages>(`/papers/${paperId}/chat/${sessionId}`, token);
}

// Live chat (POST /chat/stream, server-sent events): progress steps, the answer
// word by word, then the same response body POST /chat returns. Throws
// StreamUnavailableError when the stream can't be used at all (endpoint
// switched off, old backend, network) so the caller can use sendChatMessageApi.
export type ChatStreamEvent =
  | { type: 'step'; label: string }
  | { type: 'token'; text: string }
  | { type: 'reset' };

export class StreamUnavailableError extends Error {}

export async function streamChatMessageApi(
  token: string,
  paperId: number | string,
  message: string,
  sessionId: number | null,
  additionalPaperIds: number[] = [],
  lang: string | null = null,
  onEvent: (event: ChatStreamEvent) => void,
): Promise<ChatTurnResponse> {
  let response: Response;
  try {
    response = await fetch(`${apiBaseUrl}/papers/${paperId}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
      body: JSON.stringify({
        message,
        session_id: sessionId,
        additional_paper_ids: additionalPaperIds,
        ...(lang ? { lang } : {}),
      }),
    });
  } catch {
    throw new StreamUnavailableError('stream request failed');
  }
  if (response.status === 404 || response.status === 405 || !response.body) {
    throw new StreamUnavailableError(`stream unavailable (${response.status})`);
  }
  if (!response.ok) {
    const errorBody = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(errorBody?.detail ?? `Request failed with status ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });
    let boundary = buffer.indexOf('\n\n');
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf('\n\n');
      const kind = block.match(/^event: (.*)$/m)?.[1];
      const dataLine = block.match(/^data: (.*)$/m)?.[1];
      if (!kind || dataLine === undefined) continue;
      const data = JSON.parse(dataLine);
      if (kind === 'done') return data as ChatTurnResponse;
      if (kind === 'error') throw new Error(data.detail ?? 'Something went wrong while answering.');
      if (kind === 'step') onEvent({ type: 'step', label: data.label });
      else if (kind === 'token') onEvent({ type: 'token', text: data.text });
      else if (kind === 'reset') onEvent({ type: 'reset' });
    }
    if (done) break;
  }
  throw new Error('The answer was interrupted. Please try again.');
}

export async function sendChatMessageApi(
  token: string,
  paperId: number | string,
  message: string,
  sessionId: number | null,
  additionalPaperIds: number[] = [],
  lang: string | null = null,
): Promise<ChatTurnResponse> {
  return requestJson<ChatTurnResponse>(`/papers/${paperId}/chat`, token, {
    method: 'POST',
    body: JSON.stringify({
      message,
      session_id: sessionId,
      additional_paper_ids: additionalPaperIds,
      ...(lang ? { lang } : {}),
    }),
  });
}
