import type {
  AuthConfig,
  AuthResponse,
  Conversation,
  ConversationDetail,
  DocumentInfo,
  DocumentMeta,
  HealthInfo,
  SectionDetail,
  SectionNode,
  SendMessageResponse,
  StreamEvent,
  UploadResult,
  User,
} from "./types.ts";

const BASE: string = import.meta.env.VITE_API_BASE ?? "/api";
const LEGACY_TOKEN_KEY = "rag.access_token";

class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}

let unauthorizedHandler: (() => void) | null = null;
// The short-lived access token lives only in memory; the refresh token is an httpOnly cookie
// the browser sends to /api/auth/* automatically, so page scripts never see it.
let accessToken: string | null = null;
let refreshInFlight: Promise<AuthResponse | null> | null = null;

try {
  localStorage.removeItem(LEGACY_TOKEN_KEY);
} catch {
  // storage unavailable – nothing to clean up
}

export function onUnauthorized(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

export function getToken(): string | null {
  return accessToken;
}

export function setToken(token: string | null): void {
  accessToken = token;
}

/** Exchange the refresh cookie for a new access token. Concurrent callers share one request. */
export function refreshSession(): Promise<AuthResponse | null> {
  if (!refreshInFlight) {
    refreshInFlight = fetch(`${BASE}/auth/refresh`, { method: "POST", credentials: "include" })
      .then(async (res) => {
        if (!res.ok) return null;
        const auth = (await res.json()) as AuthResponse;
        accessToken = auth.access_token;
        return auth;
      })
      .catch(() => null)
      .finally(() => {
        refreshInFlight = null;
      });
  }
  return refreshInFlight;
}

async function readError(res: Response): Promise<string> {
  const text = await res.text().catch(() => "");
  try {
    const body: unknown = JSON.parse(text);
    if (body && typeof body === "object" && "detail" in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        return detail
          .map((d) => (d && typeof d === "object" && "msg" in d ? String((d as { msg: unknown }).msg) : String(d)))
          .join("; ");
      }
      return JSON.stringify(detail);
    }
  } catch {
    return text || res.statusText;
  }
  return text || res.statusText;
}

function isAuthEndpoint(path: string): boolean {
  return path.startsWith("/auth/") && path !== "/auth/me" && path !== "/auth/change-password";
}

async function send(path: string, init: RequestInit = {}, retried = false): Promise<Response> {
  const headers = new Headers(init.headers);
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const res = await fetch(`${BASE}${path}`, { ...init, headers, credentials: "include" });
  if (res.status === 401 && token && !isAuthEndpoint(path)) {
    if (!retried && (await refreshSession())) return send(path, init, true);
    accessToken = null;
    unauthorizedHandler?.();
  }
  if (!res.ok) throw new ApiError(res.status, await readError(res));
  return res;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  return (await (await send(path, init)).json()) as T;
}

async function requestText(path: string, init?: RequestInit): Promise<string> {
  return (await send(path, init)).text();
}

function jsonBody(method: string, body: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export const api = {
  health: () => requestJson<HealthInfo>("/health"),
  authConfig: () => requestJson<AuthConfig>("/auth/config"),
  login: (username: string, password: string) =>
    requestJson<AuthResponse>("/auth/login", jsonBody("POST", { username, password })),
  register: (username: string, password: string, displayName: string) =>
    requestJson<AuthResponse>(
      "/auth/register",
      jsonBody("POST", { username, password, display_name: displayName || null })
    ),
  me: () => requestJson<User>("/auth/me"),
  logout: () => send("/auth/logout", { method: "POST" }).then(() => undefined),
  logoutAll: () => send("/auth/logout-all", { method: "POST" }).then(() => undefined),
  changePassword: (currentPassword: string, newPassword: string) =>
    requestJson<{ changed: boolean; revoked_sessions: number }>(
      "/auth/change-password",
      jsonBody("POST", { current_password: currentPassword, new_password: newPassword })
    ),
  listDocuments: () => requestJson<{ documents: DocumentInfo[] }>("/documents"),
  uploadDocuments: (files: File[]) => {
    const form = new FormData();
    for (const f of files) form.append("files", f);
    return requestJson<UploadResult>("/documents", { method: "POST", body: form });
  },
  deleteDocument: (id: string) => requestJson<{ deleted: string }>(`/documents/${id}`, { method: "DELETE" }),
  reindexDocument: (id: string) =>
    requestJson<{ id: string; status: string }>(`/documents/${id}/reindex`, { method: "POST" }),
  getTree: (id: string) => requestJson<{ sections: SectionNode[] }>(`/documents/${id}/tree`),
  getMarkdown: (id: string) => requestText(`/documents/${id}/markdown`),
  getSection: (id: string) => requestJson<SectionDetail>(`/sections/${id}`),
  updateMetadata: (id: string, meta: Partial<DocumentMeta>) =>
    requestJson<{ document: DocumentInfo; reindex_recommended: boolean }>(
      `/documents/${id}/metadata`,
      jsonBody("PATCH", meta)
    ),
  listConversations: () => requestJson<{ conversations: Conversation[] }>("/conversations"),
  createConversation: () => requestJson<Conversation>("/conversations", jsonBody("POST", {})),
  getConversation: (id: string) => requestJson<ConversationDetail>(`/conversations/${id}`),
  renameConversation: (id: string, title: string) =>
    requestJson<Conversation>(`/conversations/${id}`, jsonBody("PATCH", { title })),
  deleteConversation: (id: string) =>
    requestJson<{ deleted: string }>(`/conversations/${id}`, { method: "DELETE" }),
  sendMessage: (conversationId: string, query: string, documentIds: string[]) =>
    requestJson<SendMessageResponse>(
      `/conversations/${conversationId}/messages`,
      jsonBody("POST", { query, document_ids: documentIds.length ? documentIds : null })
    ),
};

function parseEvent(block: string): StreamEvent | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
  }
  if (!data.length) return null;
  return { event, data: JSON.parse(data.join("\n")) } as StreamEvent;
}

export async function streamMessage(
  conversationId: string,
  query: string,
  documentIds: string[],
  onEvent: (e: StreamEvent) => void
): Promise<void> {
  const res = await send(`/conversations/${conversationId}/messages/stream`, {
    ...jsonBody("POST", { query, document_ids: documentIds.length ? documentIds : null }),
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
  });
  if (!res.body) throw new Error("Trình duyệt không hỗ trợ đọc phản hồi dạng luồng");
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value.replace(/\r\n/g, "\n");
    let cut = buffer.indexOf("\n\n");
    while (cut !== -1) {
      const parsed = parseEvent(buffer.slice(0, cut));
      buffer = buffer.slice(cut + 2);
      if (parsed) onEvent(parsed);
      cut = buffer.indexOf("\n\n");
    }
  }
  const tail = parseEvent(buffer.trim());
  if (tail) onEvent(tail);
}

export async function fetchFigure(documentId: string, name: string): Promise<Blob> {
  return (await send(`/documents/${documentId}/figures/${name}`)).blob();
}

export function errorMessage(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
