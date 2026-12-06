import { config } from "./config.js";

let runtime;

/**
 * Lazily initialize and share the OpenCV.js runtime for this page.
 * @returns {Promise<{cv: Object}>} Wraps the ready runtime to avoid assimilating its thenable.
 * @throws {Error} On script failure or timeout. The next scan can retry initialization.
 */
export function loadOpenCV() {
  // Share the script load and WASM initialization across camera and gallery sessions.
  runtime ??= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = config.opencvUrl;
    const fail = () => {
      clearTimeout(timeout);
      script.remove();
      reject(new Error("No se pudo cargar OpenCV.js."));
    };
    const timeout = setTimeout(fail, config.opencvTimeoutMs);
    script.onload = () => {
      const ready = (cv) => {
        clearTimeout(timeout);
        if (typeof cv?.Mat === "function" && typeof cv?.warpPerspective === "function") {
          // Emscripten passes back a module that is itself thenable. Wrap it to avoid promise assimilation.
          resolve({ cv });
        } else {
          fail();
        }
      };
      if (typeof window.cv?.then === "function") window.cv.then(ready, fail);
      else ready(window.cv);
    };
    script.onerror = fail;
    document.head.append(script);
  }).catch((error) => {
    runtime = undefined;
    throw error;
  });
  return runtime;
}
