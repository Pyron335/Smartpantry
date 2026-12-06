import { cameraError, openCamera } from "./camera.js";
import { config } from "./config.js";
import { createDocumentDetector } from "./document-detector.js";
import { fullFrame } from "./geometry.js";
import { decodePhoto, drawOriginal, normalizePhoto } from "./image-pipeline.js";
import { loadOpenCV } from "./opencv.js";
import { submitReceipt } from "./receipt-api.js";
import { scannerView } from "./scanner-view.js";

/**
 * Mount one scanner per form and own its session, image, and preview lifetimes.
 * @param {HTMLFormElement} form Scanner markup from the page.
 * @param {Object} callbacks Page hooks for starting a scan and receiving the server result.
 * @param {() => void} callbacks.onScanStarted Clears the previous ticket UI.
 * @param {(receipt: Object) => (void|Promise<void>)} callbacks.onResult Receives a successful upload.
 */
export function mountScanner(form, { onScanStarted, onResult }) {
  const view = scannerView(form);
  const { video, canvas } = view;
  const detect = createDocumentDetector();
  let session;
  let cv;
  let stage = "start";
  let frame;
  let original;
  let preview;
  let previewUrl;
  let busy = false;

  /** Update the controller stage and display its matching section. */
  function show(next) {
    stage = next;
    view.show(next);
  }

  /** Drop the encoded preview and revoke its object URL. */
  function clearPreview() {
    view.setPreview(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = undefined;
    preview = undefined;
  }

  /** Cancel the current session, release image resources, and return the controls to idle. */
  function reset() {
    session?.abort();
    session = undefined;
    cancelAnimationFrame(frame);
    clearPreview();
    original = undefined;
    canvas.width = canvas.height = 1;
    busy = false;
    view.setCameraReady(false);
    view.setLiveOutline(null);
  }

  /** Replace the previous session and provide a cancellation signal for the new source. */
  function start() {
    reset();
    view.setStatus();
    onScanStarted();
    session = new AbortController();
    return session;
  }

  /** Release the stream and return to the camera and gallery choices. */
  function closeCamera(message = "") {
    reset();
    show("start");
    view.setStatus(message, message ? "error" : "");
    view.focus("open-camera");
  }

  /** Open the camera, handle permission errors, and start live outline detection. */
  async function beginCamera() {
    const request = start();
    show("camera");
    view.focus("close-camera");
    view.setStatus("Esperando permiso de cámara…");
    try {
      await openCamera(video, request.signal, () => closeCamera("Se cerró la cámara. Puedes volver a abrirla."));
      if (request.signal.aborted) return;
      view.setCameraReady(true);
      view.setStatus();
      view.focus("capture-photo");
      void startLiveDetection(request.signal);
    } catch (error) {
      if (!request.signal.aborted) closeCamera(cameraError(error));
    }
  }

  video.addEventListener("resize", () => {
    if (stage === "camera" && video.videoWidth && video.videoHeight) view.setCameraReady(true);
  });

  /** Detect outlines at the configured interval on fresh frames until the camera session ends. */
  async function startLiveDetection(signal) {
    try {
      ({ cv } = await loadOpenCV());
    } catch {
      if (!signal.aborted) view.setStatus("La detección automática no está disponible. Encuadra el ticket completo.");
      return;
    }
    if (signal.aborted) return;
    let lastTime = -Infinity;
    let lastFrame;
    /** Process the next eligible video frame and schedule another frame while the session is active. */
    function tick(time) {
      if (signal.aborted) return;
      if (video.readyState >= 2 && video.currentTime !== lastFrame
        && time - lastTime >= config.liveDetectionIntervalMs) {
        lastFrame = video.currentTime;
        lastTime = time;
        try {
          view.setLiveOutline(detect(cv, video, video.videoWidth, video.videoHeight, { maxSide: config.liveDetectionSide }));
        } catch {
          view.setLiveOutline(null);
          view.setStatus("No se pudieron detectar bordes en directo. Puedes capturar el ticket.");
          return;
        }
      }
      frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  }

  /** Expose the oriented source for manual edits while still-image detection starts. */
  function prepareEditor(fromCamera, originalBytes, preparation) {
    const captured = {
      fromCamera,
      autoPreview: !fromCamera,
      corners: null,
      cropReady: false,
      cropMessage: "Buscando los bordes del ticket…",
      metrics: { original_size_bytes: originalBytes, preparation, document_detection: 0 },
    };
    original = captured;
    view.showEditor(fromCamera);
    stage = "editor";
    view.setCorners(fullFrame());
    view.setEditorBusy(false, false);
    view.setStatus(captured.cropMessage);
    view.focus("preview-original");
    void detectOriginal(captured);
  }

  /** Report whether OpenCV and actual crop corners are available for this capture. */
  function canCrop(source) {
    return Boolean(source.cropReady && source.corners);
  }

  /** Apply detected corners for the current capture and open the gallery preview when possible. */
  async function detectOriginal(captured) {
    let points;
    let ready = false;
    try {
      ({ cv } = await loadOpenCV());
      if (original !== captured) return;
      ready = true;
      const mark = performance.now();
      try {
        points = detect(cv, canvas, canvas.width, canvas.height, { maxSide: config.stillDetectionSide, still: true });
      } finally {
        captured.metrics.document_detection = performance.now() - mark;
      }
    } catch {
      // The full image is still available if the runtime or the detector fails.
    }
    if (original !== captured) return;
    if (points && !captured.corners) captured.corners = points;
    captured.cropReady = ready;
    captured.cropMessage = ready
      ? (points ? "Revisa las esquinas para incluir todo el texto." : "No se detectaron los bordes. Ajusta el recorte manualmente o usa la imagen completa.")
      : "El recorte no está disponible. Puedes usar la imagen completa.";
    if (stage === "editor" && !busy) {
      view.setCorners(captured.corners ?? fullFrame());
      view.setEditorBusy(false, canCrop(captured));
      view.setStatus(captured.cropMessage);
      if (points && captured.autoPreview) void makePreview(true);
    }
  }

  /** Draw the full camera frame into the source canvas, then release the stream. */
  function capture() {
    if (stage !== "camera" || video.readyState < 2) return;
    const mark = performance.now();
    try {
      drawOriginal(canvas, video, video.videoWidth, video.videoHeight);
      session.abort();
      cancelAnimationFrame(frame);
      prepareEditor(true, null, performance.now() - mark);
    } catch (error) {
      view.setStatus(error.message, "error");
    }
  }

  /** Decode a selected file and ignore its result if the user replaces the scan. */
  async function choose(file) {
    const request = start();
    const mark = performance.now();
    view.setStatus("Abriendo la imagen…");
    try {
      const bitmap = await decodePhoto(file);
      try {
        if (request.signal.aborted) return;
        drawOriginal(canvas, bitmap, bitmap.naturalWidth ?? bitmap.width, bitmap.naturalHeight ?? bitmap.height);
      } finally {
        bitmap.close?.();
      }
      prepareEditor(false, file.size, performance.now() - mark);
    } catch (error) {
      if (!request.signal.aborted) view.setStatus(error.message, "error");
    }
  }

  /** Prepare a local review image using the selected crop or the entire source. */
  async function makePreview(useCrop) {
    if (busy || stage !== "editor" || (useCrop && !canCrop(original))) return;
    busy = true;
    const source = original;
    source.autoPreview = false;
    view.setEditorBusy(true, false);
    view.setStatus("Preparando la vista previa…");
    try {
      // Give the browser a paint opportunity before the still image transformation.
      await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
      if (source !== original) return;
      const prepared = await normalizePhoto(canvas, useCrop ? source.corners : null, cv, source.metrics);
      if (source !== original) return;
      preview = prepared;
      previewUrl = URL.createObjectURL(preview.blob);
      view.setPreview(previewUrl);
      view.setSending(false);
      show("preview");
      view.setStatus();
      view.focus("preview-panel");
      if (config.metricsEnabled) console.info("SmartPrint scanner preview", preview.metrics);
    } catch (error) {
      if (source === original) view.setStatus(error.message, "error");
    } finally {
      if (source === original) {
        busy = false;
        view.setEditorBusy(false, canCrop(source));
      }
    }
  }

  /** Upload the reviewed JPEG and retain it for retry if the request fails. */
  async function send() {
    if (busy || stage !== "preview" || !preview) return;
    busy = true;
    view.setSending(true);
    view.setStatus("Procesando el ticket…");
    const current = preview;
    const mark = performance.now();
    let data;
    try {
      data = await submitReceipt(current.blob);
    } catch (error) {
      view.setStatus(error.message, "error");
      busy = false;
      view.setSending(false);
      return;
    } finally {
      current.metrics.latency_ms.backend_request = performance.now() - mark;
      if (config.metricsEnabled) console.info("SmartPrint scanner request", current.metrics);
    }
    reset();
    show("start");
    view.focus("open-camera");
    await onResult(data);
  }

  view.bind({
    openCamera: beginCamera,
    capture,
    closeCamera: () => closeCamera(),
    choose,
    corners: () => original.corners ?? fullFrame(),
    changeCorners(points) {
      original.corners = points;
      original.autoPreview = false;
      view.setCorners(points);
      view.setEditorBusy(false, canCrop(original));
    },
    preview: makePreview,
    edit() {
      clearPreview();
      show("editor");
      view.setCorners(original.corners ?? fullFrame());
      view.setEditorBusy(false, canCrop(original));
      view.setStatus(original.cropMessage);
      view.focus(canCrop(original) ? "preview-crop" : "preview-original");
    },
    retake() {
      if (original.fromCamera) {
        void beginCamera();
      } else {
        reset();
        show("start");
        view.setStatus();
        view.focus("photo");
      }
    },
    send,
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && stage === "camera") closeCamera();
  });
  window.addEventListener("pagehide", () => {
    if (stage === "camera") closeCamera();
  });
}
