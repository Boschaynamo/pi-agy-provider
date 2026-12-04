/**
 * AgyPiBridge — loopback MCP server (streamable HTTP) exposing active pi
 * tools to agy as `pi__<name>`, plus the pending-call store that correlates
 * agy's MCP calls with pi tool executions.
 *
 * Call flow (mirrors the replay flow, but executing):
 *   1. agy calls `pi__<tool>` → our HTTP handler enqueues a pending call and
 *      notifies the runtime (`onCall`), which pushes a synthetic
 *      `bridge_call` activity into the live AgyTurnController;
 *   2. the provider ends the pi turn with stopReason "toolUse" for the REAL
 *      pi tool (native cards, hooks, permissions, abort);
 *   3. pi executes the tool; the toolResult lands in context;
 *   4. the next streamAntigravity request re-attaches to the running agy
 *      turn, matches the toolResult by toolCallId, resolves the HTTP
 *      response, and agy continues in the same conversation.
 *
 * The handler never resolves directly from the HTTP side: it blocks until
 * the provider hands back the executed result, or times out (fail closed).
 */

import { createHash, randomUUID } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { ImageContent, JsonObject, TextContent } from "@earendil-works/pi-ai";
import { WRAPPER_TOOL_NAME } from "./prompt.ts";
import type { AgyToolMode } from "./tool-mode.ts";

export const BRIDGE_SERVER_NAME = "pi-bridge";
export const BRIDGE_TOOL_PREFIX = "pi__";
/** Per-call cap; must stay below agy's 600s turn timeout so agy can still report the failure. */
export const BRIDGE_CALL_TIMEOUT_MS = 480_000;
export const DEFAULT_BRIDGE_PROGRESS_KEEPALIVE_MS = 15_000;
/**
 * `agy`'s internal MCP client enforces a hard 180s (3m0s) per-call deadline.
 * Pi's `bash` tool has no default timeout, so an unguarded command (e.g. a hung
 * `ssh`) outlives `agy`'s 180s MCP timeout and leaves Pi blocked on the stale
 * tool call after `agy` has moved on. Default and cap bridged `bash` / `bg_wait`
 * timeouts below 180s so Pi returns a clean timeout result before `agy` drops
 * the MCP request.
 */
export const DEFAULT_BRIDGED_BASH_TIMEOUT_SECONDS = 150;
export const MAX_BRIDGED_BASH_TIMEOUT_SECONDS = 165;
export const DEFAULT_BRIDGED_BG_WAIT_TIMEOUT_MS = 150_000;
export const MAX_BRIDGED_BG_WAIT_TIMEOUT_MS = 165_000;

export interface BridgedTimeoutLimits {
  defaultBashTimeoutSeconds: number;
  maxBashTimeoutSeconds: number;
  defaultBgWaitTimeoutMs: number;
  maxBgWaitTimeoutMs: number;
}

export function resolveBridgedTimeoutLimits(
  env: NodeJS.ProcessEnv = process.env,
): BridgedTimeoutLimits {
  const rawBash = env.AGY_BRIDGE_BASH_TIMEOUT_S?.trim();
  const parsedBash = rawBash ? Number(rawBash) : Number.NaN;
  const defaultBashTimeoutSeconds =
    Number.isFinite(parsedBash) && parsedBash >= 1
      ? Math.trunc(parsedBash)
      : DEFAULT_BRIDGED_BASH_TIMEOUT_SECONDS;
  const maxBashTimeoutSeconds = Math.max(
    MAX_BRIDGED_BASH_TIMEOUT_SECONDS,
    defaultBashTimeoutSeconds,
  );
  return {
    defaultBashTimeoutSeconds,
    maxBashTimeoutSeconds,
    defaultBgWaitTimeoutMs: DEFAULT_BRIDGED_BG_WAIT_TIMEOUT_MS,
    maxBgWaitTimeoutMs: MAX_BRIDGED_BG_WAIT_TIMEOUT_MS,
  };
}

/**
 * Bound bridged tool timeout arguments below `agy`'s 180s MCP deadline so Pi
 * returns a clean timeout instead of desynchronizing Pi and `agy`. Invalid
 * user values (<= 0, non-numeric) are left untouched for Pi's own validation.
 */
export function normalizeBridgedToolArgs(
  tool: string,
  args: JsonObject,
  limits: Partial<BridgedTimeoutLimits> = {},
): JsonObject {
  const resolved = { ...resolveBridgedTimeoutLimits(), ...limits };
  if (tool === "bash") {
    const raw = (args as Record<string, unknown>).timeout;
    if (raw === undefined || raw === null) {
      return { ...args, timeout: resolved.defaultBashTimeoutSeconds };
    }
    if (typeof raw === "number" && Number.isFinite(raw) && raw > resolved.maxBashTimeoutSeconds) {
      return { ...args, timeout: resolved.maxBashTimeoutSeconds };
    }
    return args;
  }
  if (tool === "bg_wait") {
    const record = args as Record<string, unknown>;
    if (record.nonBlocking === true) return args;
    const raw = record.timeoutMs;
    if (raw === undefined || raw === null) {
      return { ...args, timeoutMs: resolved.defaultBgWaitTimeoutMs };
    }
    if (typeof raw === "number" && Number.isFinite(raw) && raw > resolved.maxBgWaitTimeoutMs) {
      return { ...args, timeoutMs: resolved.maxBgWaitTimeoutMs };
    }
    return args;
  }
  return args;
}

/**
 * Advertise the bridge timeout bounds in the MCP schema exposed to `agy`
 * without mutating Pi's original tool parameter object.
 */
export function augmentBridgedToolParameters(
  tool: string,
  parameters: unknown,
  limits: Partial<BridgedTimeoutLimits> = {},
): unknown {
  if ((tool !== "bash" && tool !== "bg_wait") || !parameters || typeof parameters !== "object") {
    return parameters;
  }
  const schema = parameters as { properties?: Record<string, unknown> };
  const props = schema.properties;
  if (!props || typeof props !== "object") return parameters;

  const resolved = { ...resolveBridgedTimeoutLimits(), ...limits };
  const key = tool === "bash" ? "timeout" : "timeoutMs";
  const prop = props[key];
  if (!prop || typeof prop !== "object") return parameters;

  const note =
    tool === "bash"
      ? `Timeout in seconds (optional; defaults to ${resolved.defaultBashTimeoutSeconds}s and capped at ${resolved.maxBashTimeoutSeconds}s over the Antigravity MCP bridge — use bg_run for longer commands)`
      : `Max wait in ms (optional; defaults to ${resolved.defaultBgWaitTimeoutMs}ms and capped at ${resolved.maxBgWaitTimeoutMs}ms over the Antigravity MCP bridge)`;

  return {
    ...schema,
    properties: {
      ...props,
      [key]: {
        ...(prop as Record<string, unknown>),
        description: note,
      },
    },
  };
}

export interface BridgeToolDef {
  /** Real pi tool name (without the `pi__` prefix). */
  name: string;
  description: string;
  /** JSON schema (typebox) for the tool parameters. */
  parameters: unknown;
}

/** Shape of pi's ToolInfo the bridge selection needs. */
export interface PiToolInfo {
  name: string;
  description?: string;
  parameters?: unknown;
  sourceInfo?: { source?: string; path?: string };
  exposure?: string;
}

/**
 * Native mode exposes active tools registered by Pi's built-in MCP extension
 * (`builtin:mcp`), with skills bridged separately as `pi__activate_skill`.
 * Pi tool mode instead exposes every active Pi builtin, extension and MCP
 * tool. Calls execute as real model tool calls in Pi, so its active tool set,
 * hooks and permissions apply. Inactive and hidden tools and the display-only
 * replay wrapper are never exposed; codemode can reach its own callable tools.
 */
const BUILTIN_MCP_PATH = "builtin:mcp";

/** Native mode bridges built-in MCP tools; Pi mode bridges the active Pi tool set. */
export function selectBridgedTools(
  tools: PiToolInfo[],
  activeNames: readonly string[],
  mode: AgyToolMode = "native",
): BridgeToolDef[] {
  const active = new Set(activeNames);
  const bridged: BridgeToolDef[] = [];
  for (const tool of tools) {
    if (!active.has(tool.name) || tool.exposure === "hidden") continue;
    if (tool.name === WRAPPER_TOOL_NAME) continue; // display-only replay wrapper
    if (mode === "native" && tool.sourceInfo?.path !== BUILTIN_MCP_PATH) continue;
    bridged.push({
      name: tool.name,
      description: tool.description ?? "",
      parameters: tool.parameters,
    });
  }
  return bridged;
}

export interface BridgeCallResult {
  /** Strings are convenient for local diagnostics and dynamic skill tools. */
  content: string | Array<TextContent | ImageContent>;
  isError: boolean;
}

export interface BridgeCall {
  id: string;
  tool: string;
  args: JsonObject;
}

export interface BridgeCallAbandonedEvent {
  id: string;
  tool: string;
  reason: string;
}

type PendingCall = BridgeCall & {
  rpcId?: number | string | null;
  resolve: (result: BridgeCallResult) => void;
  timer: NodeJS.Timeout;
};

/** A dynamically-refreshed virtual tool (one per bridged pi skill). */
interface DynamicTool {
  description: string;
  parameters: unknown;
  handler: (args: JsonObject) => Promise<BridgeCallResult>;
}

interface JsonRpcRequest {
  id?: number | string | null;
  method?: string;
  params?: {
    protocolVersion?: string;
    name?: string;
    arguments?: JsonObject;
    requestId?: string | number;
    reason?: string;
    _meta?: {
      progressToken?: string | number;
    };
  };
}

function canonicalValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonicalValue);
  if (typeof value !== "object" || value === null) return value;
  const object = value as Record<string, unknown>;
  return Object.fromEntries(
    Object.keys(object)
      .sort()
      .map((key) => [key, canonicalValue(object[key])]),
  );
}

export function canonicalJson(value: unknown): string {
  return JSON.stringify(canonicalValue(value));
}

export class AgyPiBridge {
  #tools: BridgeToolDef[] = [];
  #server: Server | undefined;
  #port = 0;
  #seq = 0;
  #pending = new Map<string, PendingCall>();
  /** Shared secret agy must send on every request; unset = no auth (tests). */
  #token: string | undefined;
  /** Unique descriptor-cache key; each agy process discovers its own private server. */
  readonly serverName: string;
  /** Callback that routes a call into the live agy turn controller. Returns false when no turn is active. */
  #onCall: ((call: BridgeCall) => boolean) | undefined;
  /** Callback fired when an in-flight bridged call is cancelled/dropped by the MCP client or times out. */
  #onCallAbandoned: ((event: BridgeCallAbandonedEvent) => void) | undefined;
  /** Source of the current active-tool snapshot, invoked once per provider request. */
  #toolSource: (() => BridgeToolDef[]) | undefined;
  /** Replaced wholesale on every skills refresh (activate_skill, or empty). */
  #dynamic = new Map<string, DynamicTool>();
  #catalogDigest = createHash("sha256").update("[]").digest("hex");
  #catalogRevision = 0;
  readonly #progressKeepaliveMs: number;

  constructor(
    serverName: string = BRIDGE_SERVER_NAME,
    options?: { progressKeepaliveMs?: number },
  ) {
    this.serverName = serverName;
    this.#progressKeepaliveMs = Math.max(
      10,
      options?.progressKeepaliveMs ?? DEFAULT_BRIDGE_PROGRESS_KEEPALIVE_MS,
    );
  }

  /** Require `token` in the x-pi-bridge-token header on every request. */
  requireToken(token: string): void {
    this.#token = token;
  }

  setOnCall(onCall: (call: BridgeCall) => boolean): void {
    this.#onCall = onCall;
  }

  setOnCallAbandoned(handler?: (event: BridgeCallAbandonedEvent) => void): void {
    this.#onCallAbandoned = handler;
  }

  setToolSource(toolSource: () => BridgeToolDef[]): void {
    this.#toolSource = toolSource;
  }

  /** Refresh the exposed-tool snapshot and report whether canonical content changed. */
  refreshTools(): boolean {
    this.#tools = this.#toolSource?.() ?? [];
    return this.#updateCatalogRevision();
  }

  /** True when `name` (unprefixed Pi tool name) is currently exposed on the bridge. */
  hasTool(name: string): boolean {
    return this.#tools.some((tool) => tool.name === name) || this.#dynamic.has(name);
  }

  /** Return the JSON schema parameters for a bridged tool, if known. */
  getToolParameters(name: string): unknown {
    return (
      this.#dynamic.get(name)?.parameters ??
      this.#tools.find((tool) => tool.name === name)?.parameters
    );
  }

  get catalogRevision(): number {
    return this.#catalogRevision;
  }

  /**
   * Replace the dynamic tool set (used for `pi__activate_skill`, handled
   * in-process without a pi toolUse round-trip). The whole set is swapped
   * so a missing catalog disappears from tools/list on the next refresh.
   */
  setDynamicTools(
    tools: Array<{
      name: string;
      description: string;
      parameters: unknown;
      handler: (args: JsonObject) => Promise<BridgeCallResult>;
    }>,
  ): void {
    this.#dynamic = new Map(tools.map((tool) => [tool.name, { ...tool }]));
    this.#updateCatalogRevision();
  }

  #updateCatalogRevision(): boolean {
    const catalog = [
      ...this.#tools
        .filter((tool) => !this.#dynamic.has(tool.name))
        .map((tool) => ({
          name: `${BRIDGE_TOOL_PREFIX}${tool.name}`,
          description:
            tool.description || `pi tool "${tool.name}" bridged into agy by ${BRIDGE_SERVER_NAME}.`,
          inputSchema: augmentBridgedToolParameters(tool.name, tool.parameters),
        })),
      ...[...this.#dynamic].map(([name, definition]) => ({
        name: `${BRIDGE_TOOL_PREFIX}${name}`,
        description: definition.description,
        inputSchema: definition.parameters,
      })),
    ].sort((a, b) => a.name.localeCompare(b.name));
    const digest = createHash("sha256").update(canonicalJson(catalog)).digest("hex");
    if (digest === this.#catalogDigest) return false;
    this.#catalogDigest = digest;
    this.#catalogRevision += 1;
    return true;
  }

  get url(): string | undefined {
    return this.#server ? `http://127.0.0.1:${this.#port}/mcp` : undefined;
  }

  get running(): boolean {
    return this.#server !== undefined;
  }

  get pendingCount(): number {
    return this.#pending.size;
  }

  start(): Promise<void> {
    if (this.#server) return Promise.resolve();
    const server = createServer((req, res) => this.#handleHttp(req, res));
    server.maxConnections = 64;
    this.#server = server;
    return new Promise((resolve, reject) => {
      const onError = (error: Error) => {
        // A failed listen must not leave the bridge marked as running.
        this.#server = undefined;
        reject(error);
      };
      server.once("error", onError);
      server.listen(0, "127.0.0.1", () => {
        server.off("error", onError);
        const addr = server.address();
        if (addr && typeof addr === "object") this.#port = addr.port;
        resolve();
      });
    });
  }

  /** Fail all pending calls and stop listening, closing keep-alive sockets immediately. */
  close(): Promise<void> {
    const server = this.#server;
    if (!server) return Promise.resolve();
    this.#server = undefined;
    this.#port = 0;
    this.cancelPendingCalls("antigravity: pi session shut down while the tool call was pending.");
    return new Promise((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections?.();
    });
  }

  /** Cancel any in-flight Pi tool calls when the upstream Antigravity turn exits early. */
  cancelPendingCalls(
    reason = "antigravity: turn ended before pi returned the tool result.",
  ): number {
    if (this.#pending.size === 0) return 0;
    let count = 0;
    for (const pending of this.#pending.values()) {
      clearTimeout(pending.timer);
      pending.resolve({ content: reason, isError: true });
      count += 1;
    }
    this.#pending.clear();
    return count;
  }

  /** True when the provider is still waiting for pi to execute this call. */
  isAwaiting(callId: string): boolean {
    return this.#pending.has(callId);
  }

  /** Hand the executed pi tool result back to the waiting agy MCP call. */
  resolveCall(callId: string, result: BridgeCallResult): boolean {
    const pending = this.#pending.get(callId);
    if (!pending) return false;
    this.#pending.delete(callId);
    clearTimeout(pending.timer);
    pending.resolve(result);
    return true;
  }

  #abandonPendingCall(callId: string, reason: string): boolean {
    const pending = this.#pending.get(callId);
    if (!pending) return false;
    this.#pending.delete(callId);
    clearTimeout(pending.timer);
    pending.resolve({ content: reason, isError: true });
    try {
      this.#onCallAbandoned?.({ id: pending.id, tool: pending.tool, reason });
    } catch {
      // Never let an observer failure break HTTP cleanup.
    }
    return true;
  }

  #abandonPendingByRpcId(rpcId: string | number, reason: string): boolean {
    for (const pending of this.#pending.values()) {
      if (pending.rpcId === rpcId) {
        return this.#abandonPendingCall(pending.id, reason);
      }
    }
    return false;
  }

  // --- HTTP / JSON-RPC -----------------------------------------------------

  #handleHttp(req: IncomingMessage, res: ServerResponse): void {
    if (this.#token !== undefined && req.headers["x-pi-bridge-token"] !== this.#token) {
      res.writeHead(403, { "content-type": "application/json" });
      res.end(JSON.stringify({ jsonrpc: "2.0", error: { code: -32000, message: "Forbidden" } }));
      return;
    }
    if (req.method !== "POST") {
      res.writeHead(405, { "content-type": "application/json" });
      res.end(
        JSON.stringify({ jsonrpc: "2.0", error: { code: -32000, message: "GET not supported" } }),
      );
      return;
    }
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => {
      let rpc: JsonRpcRequest;
      try {
        rpc = JSON.parse(Buffer.concat(chunks).toString("utf-8")) as JsonRpcRequest;
      } catch {
        res.writeHead(400, { "content-type": "application/json" });
        res.end(
          JSON.stringify({ jsonrpc: "2.0", error: { code: -32700, message: "Parse error" } }),
        );
        return;
      }
      const acceptHeader = Array.isArray(req.headers.accept)
        ? req.headers.accept.join(",")
        : (req.headers.accept ?? "");
      const progressToken = rpc.params?._meta?.progressToken;
      const useSseProgress =
        rpc.method === "tools/call" &&
        acceptHeader.includes("text/event-stream") &&
        (typeof progressToken === "string" || typeof progressToken === "number");

      let registeredCallId: string | undefined;
      let clientDisconnected = false;
      const abandonIfDisconnected = () => {
        if (res.writableEnded) return;
        clientDisconnected = true;
        if (registeredCallId) {
          this.#abandonPendingCall(
            registeredCallId,
            "antigravity: MCP HTTP client closed before Pi returned the tool result.",
          );
        }
      };
      const onRegistered = (callId: string) => {
        registeredCallId = callId;
        if (clientDisconnected || res.destroyed) {
          abandonIfDisconnected();
        }
      };

      if (useSseProgress) {
        res.writeHead(200, {
          "content-type": "text/event-stream",
          "cache-control": "no-cache",
          connection: "keep-alive",
          "mcp-session-id": SESSION_ID,
        });
        let progress = 0;
        let keepalive: NodeJS.Timeout | undefined;
        const stopKeepalive = () => {
          if (!keepalive) return;
          clearInterval(keepalive);
          keepalive = undefined;
        };
        const onSseClose = () => {
          stopKeepalive();
          abandonIfDisconnected();
        };
        const sendProgress = () => {
          if (res.writableEnded || res.destroyed) {
            stopKeepalive();
            return;
          }
          const frame = {
            jsonrpc: "2.0",
            method: "notifications/progress",
            params: {
              progressToken,
              progress: progress++,
              message: "Waiting for Pi tool execution",
            },
          };
          res.write(`event: message\ndata: ${JSON.stringify(frame)}\n\n`);
        };
        res.once("close", onSseClose);
        sendProgress();
        keepalive = setInterval(sendProgress, this.#progressKeepaliveMs);
        keepalive.unref?.();

        void this.#handleRpc(rpc, onRegistered)
          .then(
            (response) => {
              stopKeepalive();
              if (res.writableEnded || res.destroyed) return;
              if (response) {
                res.write(`event: message\ndata: ${JSON.stringify(response)}\n\n`);
              }
              res.end();
            },
            () => {
              stopKeepalive();
              if (res.writableEnded || res.destroyed) return;
              const errFrame = {
                jsonrpc: "2.0",
                id: rpc.id ?? null,
                error: { code: -32603, message: "Internal error" },
              };
              res.write(`event: message\ndata: ${JSON.stringify(errFrame)}\n\n`);
              res.end();
            },
          )
          .finally(() => {
            res.off("close", onSseClose);
            stopKeepalive();
          });
        return;
      }

      res.once("close", abandonIfDisconnected);
      void this.#handleRpc(rpc, onRegistered)
        .then(
          (response) => {
            if (res.writableEnded || res.destroyed) return;
            if (!response) {
              // Notification: no body per the streamable HTTP spec.
              res.writeHead(202);
              res.end();
              return;
            }
            res.writeHead(200, {
              "content-type": "application/json",
              "mcp-session-id": SESSION_ID,
            });
            res.end(JSON.stringify(response));
          },
          () => {
            if (res.writableEnded || res.destroyed) return;
            res.writeHead(500, { "content-type": "application/json" });
            res.end(
              JSON.stringify({ jsonrpc: "2.0", error: { code: -32603, message: "Internal error" } }),
            );
          },
        )
        .finally(() => {
          res.off("close", abandonIfDisconnected);
        });
    });
  }

  async #handleRpc(
    rpc: JsonRpcRequest,
    onRegistered?: (callId: string) => void,
  ): Promise<Record<string, unknown> | undefined> {
    const base = { jsonrpc: "2.0", id: rpc.id ?? null };
    switch (rpc.method) {
      case "initialize": {
        return {
          ...base,
          result: {
            protocolVersion: rpc.params?.protocolVersion ?? "2024-11-05",
            capabilities: { tools: {} },
            serverInfo: { name: this.serverName, version: "1.0.0" },
          },
        };
      }
      case "notifications/initialized":
        return undefined; // notification — 202, no body
      case "notifications/cancelled": {
        const requestId = rpc.params?.requestId;
        if (typeof requestId === "string" || typeof requestId === "number") {
          const detail =
            typeof rpc.params?.reason === "string" && rpc.params.reason.trim()
              ? ` (${rpc.params.reason.trim()})`
              : "";
          this.#abandonPendingByRpcId(
            requestId,
            `antigravity: MCP request cancelled by client${detail}.`,
          );
        }
        return undefined; // notification — 202, no body
      }
      case "tools/list": {
        return {
          ...base,
          result: {
            tools: [
              ...this.#tools
                .filter((tool) => !this.#dynamic.has(tool.name))
                .map((tool) => ({
                  name: `${BRIDGE_TOOL_PREFIX}${tool.name}`,
                  description:
                    tool.description ||
                    `pi tool "${tool.name}" bridged into agy by ${BRIDGE_SERVER_NAME}.`,
                  inputSchema: augmentBridgedToolParameters(tool.name, tool.parameters),
                })),
              ...[...this.#dynamic].map(([name, definition]) => ({
                name: `${BRIDGE_TOOL_PREFIX}${name}`,
                description: definition.description,
                inputSchema: definition.parameters,
              })),
            ],
          },
        };
      }
      case "tools/call": {
        const name = rpc.params?.name ?? "";
        const args = rpc.params?.arguments ?? {};
        const result = await this.#routeCall(name, args, rpc.id, onRegistered);
        return {
          ...base,
          result: {
            content:
              typeof result.content === "string"
                ? [{ type: "text", text: result.content }]
                : result.content,
            isError: result.isError,
          },
        };
      }
      default:
        return {
          ...base,
          error: { code: -32601, message: `Method not found: ${rpc.method}` },
        };
    }
  }

  /**
   * Route one `pi__<tool>` invocation into the live agy turn and wait for pi
   * to execute it. Fails closed: no active turn, unknown tool, or timeout
   * all produce an isError result rather than hanging agy.
   */
  async #routeCall(
    mcpName: string,
    args: JsonObject,
    rpcId?: number | string | null,
    onRegistered?: (callId: string) => void,
  ): Promise<BridgeCallResult> {
    if (!mcpName.startsWith(BRIDGE_TOOL_PREFIX)) {
      return {
        content: `antigravity: unknown tool "${mcpName}" — only ${BRIDGE_TOOL_PREFIX}* bridge tools exist.`,
        isError: true,
      };
    }
    const tool = mcpName.slice(BRIDGE_TOOL_PREFIX.length);
    const dynamic = this.#dynamic.get(tool);
    if (dynamic) return dynamic.handler(args);
    if (this.#tools.some((def) => def.name === tool)) {
      return this.#routeToPiTool(tool, args, rpcId, onRegistered);
    }
    return { content: `antigravity: tool "${tool}" is not currently active in pi.`, isError: true };
  }

  async #routeToPiTool(
    tool: string,
    args: JsonObject,
    rpcId?: number | string | null,
    onRegistered?: (callId: string) => void,
  ): Promise<BridgeCallResult> {
    const id = `pi-bridge-${++this.#seq}`;
    const dispatched = this.#onCall?.({ id, tool, args }) ?? false;
    if (!dispatched) {
      return {
        content: "antigravity: no active agy turn to route the tool call into.",
        isError: true,
      };
    }
    return new Promise<BridgeCallResult>((resolve) => {
      const timer = setTimeout(() => {
        this.#abandonPendingCall(
          id,
          `antigravity: pi tool "${tool}" did not return within ${Math.round(BRIDGE_CALL_TIMEOUT_MS / 1000)}s.`,
        );
      }, BRIDGE_CALL_TIMEOUT_MS);
      timer.unref?.();
      const pending: PendingCall = {
        id,
        tool,
        args,
        rpcId,
        resolve,
        timer,
      };
      this.#pending.set(id, pending);
      onRegistered?.(id);
    });
  }
}

const SESSION_ID = randomUUID();

/** Extract bridge-awaiting tool results from a pi context and resolve them. */
export function resolveBridgeResultsFromContext(
  bridge: AgyPiBridge,
  messages: readonly unknown[],
): number {
  let resolved = 0;
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i] as {
      role?: string;
      toolCallId?: string;
      isError?: boolean;
      content?: Array<TextContent | ImageContent>;
    };
    if (message?.role !== "toolResult" || !message.toolCallId) continue;
    if (!bridge.isAwaiting(message.toolCallId)) continue;
    bridge.resolveCall(message.toolCallId, {
      content: message.content ?? [],
      isError: message.isError === true,
    });
    resolved += 1;
  }
  return resolved;
}
