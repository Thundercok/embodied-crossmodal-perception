"""Local browser UI and optional OpenCV window for the overlay stream."""

from __future__ import annotations

from typing import Optional
import threading
import time

from spatial_hearing.pipeline import SpatialHearingPipeline

INDEX_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8"/>
  <title>Nghe không gian — nguyên mẫu</title>
  <style>
    body { margin: 0; background: #111; color: #f4f4f4; font-family: sans-serif; }
    header { padding: 12px 16px; background: #1c1c1c; }
    h1 { margin: 0; font-size: 22px; }
    p { margin: 6px 0 0; color: #ccc; }
    main { display: flex; gap: 16px; padding: 16px; flex-wrap: wrap; }
    img { width: min(960px, 100%); background: #000; border: 2px solid #333; }
    aside { min-width: 260px; max-width: 360px; }
    .card { background: #1c1c1c; padding: 12px; margin-bottom: 12px; border-radius: 8px; }
    .uncertain { color: #ffc440; }
    .ok { color: #7dffb0; }
  </style>
</head>
<body>
  <header>
    <h1>Nghe không gian</h1>
    <p>Âm thanh hiện ở nơi phát ra. Phụ đề tiếng Việt neo cạnh người đang nói. Chữ vàng = hệ thống chưa chắc.</p>
  </header>
  <main>
    <img id="view" alt="camera overlay"/>
    <aside>
      <div class="card"><strong>Trạng thái</strong><div id="status"></div></div>
      <div class="card"><strong>Phụ đề</strong><div id="caption"></div></div>
      <div class="card"><strong>Sự kiện</strong><div id="events"></div></div>
    </aside>
  </main>
  <script>
    const img = document.getElementById('view');
    async function tick() {
      img.src = '/frame.jpg?t=' + Date.now();
      try {
        const state = await fetch('/state.json').then(r => r.json());
        document.getElementById('status').innerHTML = (state.status || []).map(s => '<div>' + s + '</div>').join('');
        const cap = state.caption;
        const capEl = document.getElementById('caption');
        if (!cap || !cap.text) capEl.textContent = '—';
        else {
          capEl.className = cap.uncertain ? 'uncertain' : 'ok';
          capEl.textContent = cap.text + ' (' + cap.confidence + ')' + (cap.uncertain ? ' — không chắc' : '');
        }
        const ev = document.getElementById('events');
        ev.innerHTML = (state.events || []).map(e => {
          const cls = e.uncertain ? 'uncertain' : 'ok';
          const dir = e.direction_available ? (e.azimuth_deg + '°') : 'không rõ hướng';
          return '<div class="' + cls + '">' + e.label_vi + ' ' + e.confidence + ' · ' + dir + '</div>';
        }).join('') || '—';
      } catch (err) {}
    }
    setInterval(tick, 120);
    tick();
  </script>
</body>
</html>
"""


class OverlayPublisher:
    def __init__(self, pipeline: SpatialHearingPipeline) -> None:
        self.pipeline = pipeline
        self._jpeg: Optional[bytes] = None
        self._lock = threading.Lock()
        self.running = False

    def loop(self, max_frames: Optional[int] = None, realtime: bool = False) -> None:
        import cv2

        self.running = True
        frames = 0
        period = 1.0 / 15.0
        while self.running:
            t0 = time.perf_counter()
            drawn = self.pipeline.step()
            if drawn is None:
                break
            ok, buf = cv2.imencode(".jpg", drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                with self._lock:
                    self._jpeg = buf.tobytes()
            frames += 1
            if max_frames is not None and frames >= max_frames:
                break
            if realtime:
                sleep_s = period - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        self.running = False
        self.pipeline.state.running = False

    def jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg


def run_opencv_window(pipeline: SpatialHearingPipeline, max_frames: Optional[int] = None) -> None:
    import cv2

    frames = 0
    while True:
        drawn = pipeline.step()
        if drawn is None:
            break
        cv2.imshow("Nghe khong gian", drawn)
        frames += 1
        if max_frames is not None and frames >= max_frames:
            break
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


def run_browser(
    pipeline: SpatialHearingPipeline,
    host: str = "127.0.0.1",
    port: int = 8765,
    max_frames: Optional[int] = None,
    realtime: bool = True,
) -> None:
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    import uvicorn

    publisher = OverlayPublisher(pipeline)
    worker = threading.Thread(
        target=publisher.loop,
        kwargs={"max_frames": max_frames, "realtime": realtime},
        daemon=True,
    )
    worker.start()

    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get("/frame.jpg")
    def frame() -> Response:
        data = publisher.jpeg()
        if data is None:
            return Response(status_code=503)
        return Response(content=data, media_type="image/jpeg")

    @app.get("/state.json")
    def state() -> JSONResponse:
        st = pipeline.state
        caption = None
        if st.caption is not None:
            caption = {
                "text": st.caption.text,
                "confidence": st.caption.confidence,
                "uncertain": st.caption.uncertain,
                "reason": st.caption.reason,
            }
        events = [
            {
                "label_vi": e.label_vi,
                "confidence": e.confidence,
                "uncertain": e.uncertain,
                "azimuth_deg": e.azimuth_deg,
                "direction_available": e.direction_available,
            }
            for e in st.events
        ]
        return JSONResponse({"status": st.status, "caption": caption, "events": events, "running": publisher.running})

    uvicorn.run(app, host=host, port=port, log_level="warning")
    publisher.running = False
    worker.join(timeout=2.0)
