/* Handle photo selection, local preview, and upload for the SmartPrint form. */
const form = document.querySelector("#upload-form");
const input = document.querySelector("#photo");
const dropZone = document.querySelector("#drop-zone");
const preview = document.querySelector("#preview");
const uploadIcon = document.querySelector("#upload-icon");
const pickerLabel = document.querySelector("#picker-label");
const filename = document.querySelector("#filename");
const submit = document.querySelector("#submit");
const statusMessage = document.querySelector("#status");
const extractionResult = document.querySelector("#extraction-result");
const extractedItems = document.querySelector("#extracted-items");
const itemTemplate = document.querySelector("#extraction-item-template");

// Match the server's accepted media types and byte limit for immediate feedback.
const supportedTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
const maxBytes = 10_000_000;
const missingValue = "Sin dato";
const priceFormat = new Intl.NumberFormat("es-ES", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 20,
});
// Keep the selected file and its temporary preview URL for the lifetime of the selection.
let photo;
let previewUrl;

/**
 * Update the live status message and its visual state.
 * @param {string} message Message displayed to the user. An empty string clears it.
 * @param {string} [state=""] Status style. Use "success", "error", or the default for neutral messages.
 * @returns {void} Updates the status element in the page.
 */
function showStatus(message, state = "") {
  statusMessage.textContent = message;
  statusMessage.dataset.state = state;
}

/**
 * Display the purchased item lines returned by the upload API.
 * @param {{name: string|null, unit_price: number|null, purchase_location: string|null, quantity: number|null}[]} items Purchased item lines in receipt order.
 * @returns {void} Replaces the previous list and reveals the results panel.
 */
function showExtraction(items) {
  const rows = document.createDocumentFragment();
  for (const { name, unit_price: unitPrice, purchase_location: purchaseLocation, quantity } of items) {
    const row = itemTemplate.content.cloneNode(true);
    row.querySelector('[data-field="name"]').textContent = name ?? "Artículo sin identificar";
    row.querySelector('[data-field="unit_price"]').textContent =
      unitPrice === null ? missingValue : priceFormat.format(unitPrice);
    row.querySelector('[data-field="quantity"]').textContent = quantity ?? missingValue;
    row.querySelector('[data-field="purchase_location"]').textContent = purchaseLocation ?? missingValue;
    rows.append(row);
  }
  extractedItems.replaceChildren(rows);
  extractionResult.hidden = false;
}

/**
 * Check a selected file and prepare its local preview for upload.
 * @param {File|undefined} file First file from the picker or drop. An absent file leaves the current selection in place.
 * @returns {void} Updates the preview and enables submission when the file passes the local checks.
 */
function selectPhoto(file) {
  if (!file) return;

  // Release the previous preview before replacing the current selection.
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  preview.removeAttribute("src");
  preview.hidden = true;
  uploadIcon.hidden = false;
  pickerLabel.textContent = "Seleccionar foto";
  filename.hidden = true;
  submit.disabled = true;
  photo = undefined;
  extractionResult.hidden = true;
  showStatus("");

  if (!supportedTypes.has(file.type)) {
    showStatus("Selecciona una imagen JPG, PNG o WebP.", "error");
    return;
  }
  if (file.size === 0 || file.size > maxBytes) {
    showStatus("Selecciona una foto de hasta 10 MB que no esté vacía.", "error");
    return;
  }

  photo = file;
  previewUrl = URL.createObjectURL(photo);
  preview.src = previewUrl;
  preview.hidden = false;
  uploadIcon.hidden = true;
  pickerLabel.textContent = "Cambiar foto";
  filename.textContent = photo.name;
  filename.hidden = false;
  submit.disabled = false;
}

/**
 * Read the file from the picker and reset the native input so the same file can be selected again.
 * The callback reads the input directly and takes no parameters.
 * @returns {void}
 */
input.addEventListener("change", () => {
  selectPhoto(input.files[0]);
  input.value = "";
});

/**
 * Allow dropping a file and highlight the picker while it is available.
 * @param {DragEvent} event Browser event fired while an item is over the picker.
 * @returns {void}
 */
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!input.disabled) dropZone.classList.add("dragging");
});

/**
 * Clear the drag highlight when the item leaves the picker.
 * The callback takes no parameters.
 * @returns {void}
 */
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));

/**
 * Handle a drop without opening the file in the browser or changing an upload in progress.
 * @param {DragEvent} event Browser event whose dataTransfer holds the dropped files.
 * @returns {void} Passes the first file to the selection handler when the picker is available.
 */
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  if (!input.disabled) selectPhoto(event.dataTransfer.files[0]);
});

/**
 * Submit the selected photo and display the server result in the current page.
 * @param {SubmitEvent} event Form event whose default navigation is prevented.
 * @returns {Promise<void>} Resolves after the interface reflects success or an error.
 */
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!photo || submit.disabled) return;

  submit.disabled = true;
  input.disabled = true;
  submit.textContent = "Procesando…";
  showStatus("Procesando la foto del ticket…");

  try {
    // Send the original image bytes as the request body with the image media type.
    const response = await fetch("/api/photos", {
      method: "POST",
      headers: { "Content-Type": photo.type },
      body: photo,
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      showStatus(data?.detail || "No se pudo procesar la foto. Inténtalo de nuevo.", "error");
      submit.disabled = false;
      return;
    }

    if (!data.extraction) {
      showStatus("Foto recibida. Activa la extracción con IA en el servidor para ver los datos.");
    } else if (data.extraction.items.length === 0) {
      showStatus("No se encontraron artículos legibles en la foto.");
    } else {
      showExtraction(data.extraction.items);
      showStatus("Artículos extraídos.", "success");
    }
  } catch {
    showStatus("No se pudo conectar con el servidor. Inténtalo de nuevo.", "error");
    submit.disabled = false;
  } finally {
    input.disabled = false;
    submit.textContent = "Subir foto";
  }
});
