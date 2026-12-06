const jobRoute = /^\/jobs\/([a-f0-9]{32})(?:\/(audio|instrumental|analyze|render|result))?$/;
const jobs = {
  audio: "PUT",
  instrumental: "PUT",
  analyze: "POST",
  render: "POST",
  result: "GET",
  status: "GET",
};
const maxBytes = 100_000_000;

function json(body, status = 200) {
  return Response.json(body, {
    status,
    headers: { "cache-control": "no-store" },
  });
}

const origin = "http://127.0.0.1:8765";

async function health(env) {
  const configured = Boolean(env.LYRIC_ORIGIN);
  if (configured) {
    try {
      const response = await env.LYRIC_ORIGIN.fetch(origin + "/healthz", {
        redirect: "manual",
        signal: AbortSignal.timeout(5_000),
      });
      if (response.ok) {
        const state = await response.json();
        if (state.service === "lyric-edit-origin") {
          const ready = state.singing_editor_installed === true;
          return json({
            service: "lyric-edit",
            origin_configured: true,
            origin_connected: true,
            singing_editor_installed: ready,
          }, ready ? 200 : 503);
        }
      }
    } catch {
      // A disconnected PC or an inactive server leaves the status unavailable.
    }
  }
  return json({
    service: "lyric-edit",
    origin_configured: configured,
    origin_connected: false,
  }, 503);
}

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    const method = request.method;

    if (pathname === "/healthz" && method === "GET") {
      return health(env);
    }

    const match = jobRoute.exec(pathname);
    if (!(pathname === "/jobs" && method === "POST") &&
        !(match && jobs[match[2] ?? "status"] === method)) {
      return json({ detail: "경로를 찾을 수 없습니다." }, 404);
    }

    if (!/^Bearer [\x21-\x7e]{1,512}$/.test(request.headers.get("authorization") ?? "")) {
      return json({ detail: "서버 액세스 키를 확인하세요." }, 401);
    }
    if (!env.LYRIC_ORIGIN) {
      return json({ detail: "음원 처리 서버를 연결하는 중입니다." }, 503);
    }
    if (Number(request.headers.get("content-length")) > maxBytes) {
      return json({ detail: "파일당 최대 100 MB까지 업로드할 수 있습니다." }, 413);
    }

    try {
      const upstream = new URL(pathname, origin);
      const headers = new Headers();
      for (const name of ["authorization", "content-type", "range", "if-range"]) {
        const value = request.headers.get(name);
        if (value) headers.set(name, value);
      }
      const options = { method, headers, redirect: "manual" };
      if (request.body) {
        options.body = request.body;
        options.duplex = "half";
      }
      const response = await env.LYRIC_ORIGIN.fetch(upstream, options);
      if (response.status >= 300 && response.status < 400) {
        return json({ detail: "음원 처리 서버 주소를 확인하세요." }, 502);
      }
      const responseHeaders = new Headers();
      for (const name of ["content-type", "content-disposition", "content-length",
                          "content-range", "accept-ranges"]) {
        const value = response.headers.get(name);
        if (value) responseHeaders.set(name, value);
      }
      responseHeaders.set("cache-control", "private, no-store");
      return new Response(response.body, { status: response.status, headers: responseHeaders });
    } catch {
      return json({ detail: "음원 처리 서버에 연결할 수 없습니다." }, 502);
    }
  },
};
