/**
 * Send a prepared image as the raw upload body and check the response shape.
 * @param {Blob} blob Encoded receipt image whose MIME type becomes the Content-Type header.
 * @returns {Promise<Object>} Validated image metadata and optional extraction data.
 * @throws {Error} With the server's display message or a local fallback.
 */
export async function submitReceipt(blob) {
  let response;
  let data;
  try {
    // FastAPI streams the raw body and validates its image media type.
    response = await fetch("/api/photos", {
      method: "POST",
      headers: { "Content-Type": blob.type },
      body: blob,
    });
    data = await response.json().catch(() => null);
  } catch {
    throw new Error("No se pudo conectar con el servidor. Inténtalo de nuevo.");
  }
  if (!response.ok || data?.media_type !== blob.type
    || ![data.size_bytes, data.width, data.height].every((value) => Number.isInteger(value) && value > 0)
    || (data.extraction != null && !Array.isArray(data.extraction.items))) {
    throw new Error(typeof data?.detail === "string" ? data.detail : "No se pudo procesar el ticket. Inténtalo de nuevo.");
  }
  return data;
}
