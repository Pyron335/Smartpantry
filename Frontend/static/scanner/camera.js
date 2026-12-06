/**
 * Attach a live camera stream to the video element and wait for playback.
 * @param {HTMLVideoElement} video Element owned by the scanner view.
 * @param {AbortSignal} signal Camera session lifetime. Aborting stops all tracks.
 * @param {() => void} onEnded Handler for a video track that ends on its own.
 * @returns {Promise<void>} Resolves when the stream is playing.
 * @throws {Error} If the browser lacks access, streaming fails, or the session is cancelled.
 */
export async function openCamera(video, signal, onEnded) {
  if (!window.isSecureContext) {
    throw new Error("Para usar la cámara, abre SmartPrint con HTTPS o desde localhost. También puedes elegir una foto.");
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Este navegador no ofrece acceso a la cámara. Puedes elegir una foto de la galería.");
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: { ideal: "environment" },
      width: { ideal: 2560 },
      height: { ideal: 1920 },
    },
  });
  const stop = () => {
    for (const track of stream.getTracks()) track.stop();
    if (video.srcObject === stream) video.srcObject = null;
  };
  if (signal.aborted) {
    stop();
    signal.throwIfAborted();
  }
  const tracks = stream.getVideoTracks();
  if (!tracks.some((track) => track.readyState === "live")) {
    stop();
    throw new DOMException("No hay una señal de vídeo activa.", "NotReadableError");
  }
  signal.addEventListener("abort", stop, { once: true });
  for (const track of tracks) {
    track.addEventListener("ended", onEnded, { once: true, signal });
  }
  video.srcObject = stream;
  try {
    await video.play();
    signal.throwIfAborted();
  } catch (error) {
    stop();
    throw error;
  }
}

/** Convert an access or playback error into a message for the scanner UI. */
export function cameraError(error) {
  switch (error.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "No se concedió acceso a la cámara. Revisa los permisos del navegador o elige una foto.";
    case "NotFoundError":
      return "No hay una cámara disponible. Puedes elegir una foto de la galería.";
    case "NotReadableError":
    case "AbortError":
      return "La cámara no está disponible. Si otra aplicación la está usando, ciérrala o elige una foto.";
    default:
      return error.message || "No se pudo abrir la cámara.";
  }
}
