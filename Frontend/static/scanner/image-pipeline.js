import { config } from "./config.js";
import { isConvexQuad, normalizedSize, quadDimensions } from "./geometry.js";

/** Reject images or crops below the scanner's minimum short and long edges. */
function validateDimensions(width, height) {
  if (Math.min(width, height) < config.minShortSide || Math.max(width, height) < config.minLongSide) {
    throw new Error("La imagen tiene poca resolución. Acerca la cámara o elige una foto más nítida.");
  }
}

/**
 * Check gallery file signatures and decode a browser image with its orientation applied.
 * @param {File} file Local JPEG, PNG, or WebP selection.
 * @returns {Promise<ImageBitmap|HTMLImageElement>} Decoded source. The caller closes a bitmap after drawing.
 * @throws {Error} If the file exceeds the input limit or cannot be decoded.
 */
export async function decodePhoto(file) {
  if (!file.size || file.size > config.maxInputBytes) {
    throw new Error("Elige una imagen de hasta 25 MB.");
  }
  const header = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  const startsWith = (bytes, offset = 0) => bytes.every((byte, index) => byte === header[offset + index]);
  const jpeg = startsWith([0xff, 0xd8, 0xff]);
  const png = startsWith([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const webp = startsWith([0x52, 0x49, 0x46, 0x46]) && startsWith([0x57, 0x45, 0x42, 0x50], 8);
  if (!jpeg && !png && !webp) throw new Error("Elige una imagen JPG, PNG o WebP.");

  if (typeof createImageBitmap === "function") {
    try {
      // Apply EXIF orientation once while decoding.
      return await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch {
      // The native image decoder is a fallback on browsers with partial ImageBitmap support.
    }
  }
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return image;
  } catch {
    throw new Error("No se pudo leer la imagen. Prueba con otra foto.");
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Draw an oriented camera frame or gallery image onto the editable source canvas.
 * @param {HTMLCanvasElement} canvas Scanner-owned canvas that will be resized.
 * @param {CanvasImageSource} source Decoded image or active video frame.
 * @param {number} width Source width in pixels.
 * @param {number} height Source height in pixels.
 * @throws {Error} When the decoded dimensions exceed the scanner budget or are too small.
 */
export function drawOriginal(canvas, source, width, height) {
  validateDimensions(width, height);
  if (width * height > config.maxInputPixels || Math.max(width, height) > 16000) {
    throw new Error("La foto es demasiado grande. Elige una imagen de hasta 25 megapíxeles.");
  }
  canvas.width = width;
  canvas.height = height;
  // An opaque white background preserves transparent PNGs when encoding to JPEG.
  const context = canvas.getContext("2d", { alpha: false });
  context.fillStyle = "#fff";
  context.fillRect(0, 0, width, height);
  context.drawImage(source, 0, 0, width, height);
}

/** Read the crop's bounding rectangle and translate its corners to local pixel coordinates. */
function cropBounds(source, corners) {
  if (!isConvexQuad(corners)) throw new Error("Ajusta las cuatro esquinas sin cruzar los bordes.");
  const points = corners.map(({ x, y }) => ({
    x: x * (source.width - 1), y: y * (source.height - 1),
  }));
  const left = Math.floor(Math.min(...points.map(({ x }) => x)));
  const top = Math.floor(Math.min(...points.map(({ y }) => y)));
  const right = Math.ceil(Math.max(...points.map(({ x }) => x)));
  const bottom = Math.ceil(Math.max(...points.map(({ y }) => y)));
  const size = quadDimensions(points);
  const width = Math.round(size.width) + 1;
  const height = Math.round(size.height) + 1;
  validateDimensions(width, height);
  return {
    pixels: source.getContext("2d", { alpha: false }).getImageData(left, top, right - left + 1, bottom - top + 1),
    points: points.flatMap(({ x, y }) => [x - left, y - top]),
    size: normalizedSize(width, height),
  };
}

/** Warp the crop directly to its output size and release intermediate OpenCV matrices. */
function rectify(cv, crop) {
  const { pixels, points, size: { width, height } } = crop;
  const original = cv.matFromImageData(pixels);
  const source = cv.matFromArray(4, 1, cv.CV_32FC2, points);
  const target = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, width - 1, 0, width - 1, height - 1, 0, height - 1]);
  const output = new cv.Mat();
  let transform;
  try {
    transform = cv.getPerspectiveTransform(source, target);
    cv.warpPerspective(original, output, transform, new cv.Size(width, height),
      cv.INTER_LINEAR, cv.BORDER_REPLICATE);
    const canvas = document.createElement("canvas");
    cv.imshow(canvas, output);
    return canvas;
  } finally {
    transform?.delete();
    output.delete();
    target.delete();
    source.delete();
    original.delete();
  }
}

/** Draw a resized copy when the full-image path requires different dimensions. */
function resize(source, { width, height }) {
  if (source.width === width && source.height === height) return source;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { alpha: false });
  context.imageSmoothingQuality = "high";
  context.drawImage(source, 0, 0, width, height);
  return canvas;
}

/** Resolve the browser's JPEG encoder result, which may be null on failure. */
function encode(canvas, quality) {
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
}

/**
 * Produce the JPEG used for both review and upload while preserving the original canvas.
 * @param {HTMLCanvasElement} original Full oriented image.
 * @param {Array<{x: number, y: number}>|null} corners Clockwise normalized crop or null for the full image.
 * @param {Object|undefined} cv Initialized OpenCV runtime, required for perspective correction.
 * @param {Object} captureMetrics Byte count and timings gathered before normalization.
 * @returns {Promise<{blob: Blob, metrics: Object}>} Encoded image and per-stage performance data.
 * @throws {Error} If a crop is invalid or a usable JPEG cannot be produced.
 */
export async function normalizePhoto(original, corners, cv, captureMetrics) {
  const start = performance.now();
  const latency = {
    document_detection: captureMetrics.document_detection,
    cropping: 0,
    perspective_correction: 0,
    resizing: 0,
    compression: 0,
    total_normalization: 0,
    backend_request: null,
  };

  let normalized = original;
  try {
    let mark = performance.now();
    if (corners) {
      const crop = cropBounds(original, corners);
      latency.cropping = performance.now() - mark;
      mark = performance.now();
      normalized = rectify(cv, crop);
      latency.perspective_correction = performance.now() - mark;
    } else {
      normalized = resize(original, normalizedSize(original.width, original.height));
      latency.resizing = performance.now() - mark;
    }

    mark = performance.now();
    let blob = await encode(normalized, config.jpegQuality);
    if (blob?.size > config.maxUploadBytes) blob = await encode(normalized, config.minJpegQuality);
    latency.compression = performance.now() - mark;
    if (!blob?.size || blob.type !== "image/jpeg" || blob.size > config.maxUploadBytes) {
      throw new Error("No se pudo preparar un JPEG de hasta 10 MB. Ajusta el recorte o elige otra foto.");
    }
    latency.total_normalization = captureMetrics.preparation + latency.document_detection + performance.now() - start;
    const bytes = captureMetrics.original_size_bytes;
    return {
      blob,
      metrics: {
        image_processing: {
          original_size_bytes: bytes,
          normalized_size_bytes: blob.size,
          compression_ratio: bytes ? +(100 * (1 - blob.size / bytes)).toFixed(2) : null,
          original_width: original.width,
          original_height: original.height,
          normalized_width: normalized.width,
          normalized_height: normalized.height,
        },
        latency_ms: latency,
      },
    };
  } finally {
    if (normalized !== original) normalized.width = normalized.height = 1;
  }
}
