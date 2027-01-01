#!/usr/bin/env python3
"""
Shared MCP (Model Context Protocol) runtime, RBAC policy, path sanitization,
and FastMCP bridge for HCI_2.1 domain MCP servers.

Works in two modes seamlessly:
  1. Official Python MCP SDK (`mcp.server.fastmcp.FastMCP`) when `mcp` is installed
     (stdio or Streamable HTTP transport).
  2. Built-in JSON-RPC 2.0 MCP router (`MCPServerApp.handle_jsonrpc` / `call_tool`
     / `read_resource` / `serve_stdio`) for zero-dependency in-process orchestration
     and deterministic contract testing.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MCP_PROTOCOL_VERSION = "2025-03-26"
_BASENAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


class MCPToolError(Exception):
    """Structured domain error returned by an MCP tool."""

    def __init__(self, message: str, *, code: str = "tool_error", status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class AuthError(MCPToolError):
    """Raised when a caller lacks the required MCP scope or bearer token."""

    def __init__(self, message: str = "Unauthorized MCP call") -> None:
        super().__init__(message, code="unauthorized", status_code=403)


def validate_basename(basename: str) -> str:
    """Enforce ISSUE-002 safe basename regex to block path traversal."""
    if not isinstance(basename, str) or not _BASENAME_RE.fullmatch(basename):
        raise MCPToolError(
            f"Invalid basename '{basename}': must match ^[A-Za-z0-9_\\-]+$",
            code="invalid_basename",
            status_code=400,
        )
    return basename


def resolve_default_dataset_dir() -> Path:
    env_dir = os.environ.get("HCI21_DATASET_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    hci_dir = Path(__file__).resolve().parent.parent
    return hci_dir.parent / "gdrive_dataset"


@dataclass(frozen=True)
class AuthContext:
    """Caller identity and granted scopes for MCP tool authorization."""

    principal: str = "local"
    scopes: frozenset[str] = field(default_factory=lambda: frozenset({"*"}))
    token: str | None = None

    def has_scope(self, required_scope: str | None) -> bool:
        if not required_scope:
            return True
        if "*" in self.scopes or required_scope in self.scopes:
            return True
        # Prefix wildcard support, e.g. "qa:*" matches "qa:read"
        prefix = required_scope.split(":", 1)[0]
        return f"{prefix}:*" in self.scopes


def resolve_auth_context_from_token(token: str | None) -> AuthContext:
    """
    Resolve bearer token against optional environment policy:
      - HCI21_MCP_AUTH_TOKENS='{"tok_qa": ["qa:read"], "tok_admin": ["*"]}'
      - HCI21_API_KEY='secret' (grants wildcard '*')
    If neither env var is configured, returns permissive local context.
    """
    raw_map = os.environ.get("HCI21_MCP_AUTH_TOKENS", "").strip()
    single_key = os.environ.get("HCI21_API_KEY", "").strip()
    if not raw_map and not single_key:
        return AuthContext(principal="local_dev", scopes=frozenset({"*"}), token=token)

    if not token:
        raise AuthError("Missing bearer token / API key.")

    if raw_map:
        try:
            mapping = json.loads(raw_map)
        except Exception as exc:
            raise AuthError(f"Invalid HCI21_MCP_AUTH_TOKENS configuration: {exc}") from exc
        if token in mapping:
            scopes = frozenset(str(s) for s in (mapping[token] or []))
            return AuthContext(principal="token_client", scopes=scopes, token=token)

    if single_key and token == single_key:
        return AuthContext(principal="api_key_client", scopes=frozenset({"*"}), token=token)

    raise AuthError("Invalid bearer token / API key.")


@dataclass
class ToolSpec:
    name: str
    description: str
    handler: Callable[..., Any]
    input_schema: dict[str, Any]
    required_scope: str | None = None
    read_only: bool = False


@dataclass
class ResourceSpec:
    uri_template: str
    name: str
    description: str
    handler: Callable[..., Any]
    mime_type: str = "application/json"
    required_scope: str | None = None


@dataclass
class PromptSpec:
    name: str
    description: str
    handler: Callable[..., Any]
    arguments: list[dict[str, Any]] = field(default_factory=list)


def _infer_json_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("self", "auth"):
            continue
        ann = str(param.annotation)
        jtype = "string"
        if "int" in ann and "float" not in ann:
            jtype = "integer"
        elif "float" in ann:
            jtype = "number"
        elif "bool" in ann:
            jtype = "boolean"
        elif "list" in ann or "List" in ann:
            jtype = "array"
        elif "dict" in ann or "Dict" in ann:
            jtype = "object"
        props[pname] = {"type": jtype}
        if param.default is inspect._empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


def _match_uri_template(template: str, uri: str) -> dict[str, str] | None:
    pattern = re.sub(r"\{([A-Za-z0-9_]+)\}", r"(?P<\1>[^/]+)", re.escape(template).replace(r"\{", "{").replace(r"\}", "}"))
    m = re.fullmatch(pattern, uri)
    return m.groupdict() if m else None


class MCPServerApp:
    """
    Lightweight, typed MCP server container supporting in-process calls,
    raw JSON-RPC 2.0 dispatch, stdio serving, and official FastMCP export.
    """

    def __init__(self, name: str, *, version: str = "2.1.0", description: str = "") -> None:
        self.name = name
        self.version = version
        self.description = description
        self._tools: dict[str, ToolSpec] = {}
        self._resources: list[ResourceSpec] = []
        self._prompts: dict[str, PromptSpec] = {}

    def tool(
        self,
        *,
        name: str | None = None,
        description: str = "",
        required_scope: str | None = None,
        read_only: bool = False,
        input_schema: dict[str, Any] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tname = name or fn.__name__
            doc = description or (inspect.getdoc(fn) or "").strip()
            schema = input_schema or _infer_json_schema(fn)
            self._tools[tname] = ToolSpec(
                name=tname,
                description=doc,
                handler=fn,
                input_schema=schema,
                required_scope=required_scope,
                read_only=read_only,
            )
            return fn

        return decorator

    def resource(
        self,
        uri_template: str,
        *,
        name: str | None = None,
        description: str = "",
        mime_type: str = "application/json",
        required_scope: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self._resources.append(
                ResourceSpec(
                    uri_template=uri_template,
                    name=name or fn.__name__,
                    description=description or (inspect.getdoc(fn) or "").strip(),
                    handler=fn,
                    mime_type=mime_type,
                    required_scope=required_scope,
                )
            )
            return fn

        return decorator

    def prompt(
        self,
        *,
        name: str | None = None,
        description: str = "",
        arguments: list[dict[str, Any]] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            pname = name or fn.__name__
            self._prompts[pname] = PromptSpec(
                name=pname,
                description=description or (inspect.getdoc(fn) or "").strip(),
                handler=fn,
                arguments=list(arguments or []),
            )
            return fn

        return decorator

    # ── Introspection & Direct Execution ──────────────────────────────────────
    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": t.input_schema,
                "annotations": {
                    "readOnlyHint": t.read_only,
                    "requiredScope": t.required_scope,
                },
            }
            for t in self._tools.values()
        ]

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uriTemplate": r.uri_template,
                "name": r.name,
                "description": r.description,
                "mimeType": r.mime_type,
            }
            for r in self._resources
        ]

    def list_prompts(self) -> list[dict[str, Any]]:
        return [
            {
                "name": p.name,
                "description": p.description,
                "arguments": p.arguments,
            }
            for p in self._prompts.values()
        ]

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        auth: AuthContext | None = None,
    ) -> dict[str, Any]:
        if tool_name not in self._tools:
            raise MCPToolError(f"Unknown tool '{tool_name}' on {self.name}", code="unknown_tool", status_code=404)
        spec = self._tools[tool_name]
        ctx = auth if auth is not None else resolve_auth_context_from_token(None)
        if not ctx.has_scope(spec.required_scope):
            raise AuthError(
                f"Principal '{ctx.principal}' lacks required scope '{spec.required_scope}' for {self.name}.{tool_name}"
            )
        t0 = time.perf_counter()
        args = dict(arguments or {})
        sig = inspect.signature(spec.handler)
        if "auth" in sig.parameters:
            args["auth"] = ctx
        result = spec.handler(**args)
        duration_ms = int((time.perf_counter() - t0) * 1000)
        if isinstance(result, dict):
            return {
                **result,
                "_mcp": {
                    "server": self.name,
                    "tool": tool_name,
                    "duration_ms": duration_ms,
                },
            }
        return {
            "result": result,
            "_mcp": {"server": self.name, "tool": tool_name, "duration_ms": duration_ms},
        }

    def read_resource(
        self,
        uri: str,
        *,
        auth: AuthContext | None = None,
    ) -> dict[str, Any]:
        ctx = auth if auth is not None else resolve_auth_context_from_token(None)
        for spec in self._resources:
            params = _match_uri_template(spec.uri_template, uri)
            if params is not None:
                if not ctx.has_scope(spec.required_scope):
                    raise AuthError(
                        f"Principal '{ctx.principal}' lacks scope '{spec.required_scope}' for resource {uri}"
                    )
                content = spec.handler(**params)
                return {
                    "uri": uri,
                    "mimeType": spec.mime_type,
                    "text": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                }
        raise MCPToolError(f"Resource not found: {uri}", code="resource_not_found", status_code=404)

    def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if name not in self._prompts:
            raise MCPToolError(f"Prompt not found: {name}", code="prompt_not_found", status_code=404)
        spec = self._prompts[name]
        return spec.handler(**(arguments or {}))

    # ── JSON-RPC 2.0 MCP Dispatch ─────────────────────────────────────────────
    def handle_jsonrpc(
        self,
        request: dict[str, Any],
        *,
        auth: AuthContext | None = None,
    ) -> dict[str, Any]:
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}
        try:
            if method == "initialize":
                res = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                    "serverInfo": {"name": self.name, "version": self.version},
                }
            elif method == "tools/list":
                res = {"tools": self.list_tools()}
            elif method == "tools/call":
                tname = params.get("name", "")
                targs = params.get("arguments") or {}
                out = self.call_tool(tname, targs, auth=auth)
                res = {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    "structuredContent": out,
                    "isError": False,
                }
            elif method == "resources/list":
                res = {"resources": self.list_resources()}
            elif method == "resources/read":
                uri = params.get("uri", "")
                res = {"contents": [self.read_resource(uri, auth=auth)]}
            elif method == "prompts/list":
                res = {"prompts": self.list_prompts()}
            elif method == "prompts/get":
                res = self.get_prompt(params.get("name", ""), params.get("arguments"))
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": res}
        except MCPToolError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {"ok": False, "error": exc.message, "error_code": exc.code},
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    "isError": True,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    # ── Official FastMCP Bridge & Standalone CLI Runner ───────────────────────
    def to_fastmcp(self) -> Any:
        """Export registered tools/resources into an official `mcp.server.fastmcp.FastMCP` instance."""
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        fm = FastMCP(self.name)
        for spec in self._tools.values():
            fm.tool(name=spec.name, description=spec.description)(spec.handler)
        for rspec in self._resources:
            fm.resource(rspec.uri_template, name=rspec.name, description=rspec.description)(rspec.handler)
        return fm

    def serve_stdio(self) -> None:
        """Run as a standards-compliant stdio MCP server (uses FastMCP if installed)."""
        try:
            fm = self.to_fastmcp()
            fm.run(transport="stdio")
            return
        except ImportError:
            pass

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            else:
                resp = self.handle_jsonrpc(req)
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    def run_cli(self, argv: list[str] | None = None) -> None:
        import argparse

        parser = argparse.ArgumentParser(description=f"Run {self.name} MCP server")
        parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=8100)
        args = parser.parse_args(argv)

        if args.transport == "streamable-http":
            fm = self.to_fastmcp()
            fm.run(transport="streamable-http", host=args.host, port=args.port)
        else:
            self.serve_stdio()
