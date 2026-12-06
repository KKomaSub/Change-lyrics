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

function authorized(request, key) {
  const actual = request.headers.get("authorization") ?? "";
  const encoder = new TextEncoder();
  const expected = encoder.encode(`Bearer ${key}`);
  const received = encoder.encode(actual);
  return received.length === expected.length &&
    crypto.subtle.timingSafeEqual(received, expected);
}

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    const method = request.method;
    const configured = Boolean(env.ORIGIN_URL && env.LYRIC_KEY);

    if (pathname === "/healthz" && method === "GET") {
      return json({ service: "lyric-edit", origin_configured: configured });
    }

    const match = jobRoute.exec(pathname);
    if (!(pathname === "/jobs" && method === "POST") &&
        !(match && jobs[match[2] ?? "status"] === method)) {
      return json({ detail: "경로를 찾을 수 없습니다." }, 404);
    }

    if (!configured) {
      return json({ detail: "음원 처리 서버를 연결하는 중입니다." }, 503);
    }
    if (!authorized(request, env.LYRIC_KEY)) {
      return json({ detail: "서버 액세스 키를 확인하세요." }, 401);
    }
    if (Number(request.headers.get("content-length")) > maxBytes) {
      return json({ detail: "파일당 최대 100 MB까지 업로드할 수 있습니다." }, 413);
    }

    try {
      const upstream = new URL(pathname, env.ORIGIN_URL);
      if (upstream.protocol !== "https:") throw new Error("HTTPS origin required");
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
      const response = await fetch(upstream, options);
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
