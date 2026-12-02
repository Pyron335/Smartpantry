/* Handle receipt uploads and display the saved purchase lines. */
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
const receiptDetails = document.querySelector("#receipt-details");
const extractedItems = document.querySelector("#extracted-items");
const itemTemplate = document.querySelector("#extraction-item-template");
const savedProductsStatus = document.querySelector("#saved-products-status");
const savedProductGroups = document.querySelector("#saved-product-groups");
const savedProductTemplate = document.querySelector("#saved-product-template");
const savedProductsLink = document.querySelector("#saved-products-link");

// Match the server's accepted media types and byte limit for immediate feedback.
const supportedTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
const maxBytes = 10_000_000;
const missingValue = "Sin dato";
const priceFormat = new Intl.NumberFormat("es-ES", {
  style: "currency",
  currency: "EUR",
  maximumFractionDigits: 6,
});
const quantityFormat = new Intl.NumberFormat("es-ES", { maximumFractionDigits: 6 });
const catalogOrder = new Intl.Collator("es-ES", { sensitivity: "base" });
const dateFormat = new Intl.DateTimeFormat("es-ES", { dateStyle: "medium", timeZone: "UTC" });
const reviewMessages = {
  missing_name: "Producto sin identificar.",
  missing_subcategory: "Falta la subcategoría.",
  missing_line_total: "Falta el importe total de la línea.",
};
// Keep the selected file and its temporary preview URL for the lifetime of the selection.
let photo;
let previewUrl;
let subcategoryLabels;
let savedProductsRequest;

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

function formatPurchasedQuantity({ quantity, weight_kg: weight }) {
  if (weight != null) return `${quantityFormat.format(weight)} kg`;
  return quantity == null ? missingValue : `${quantity} ud.`;
}

function formatUnitPrice({ unit_price: price, quantity, weight_kg: weight }) {
  if (price == null || (weight == null && quantity == null)) return missingValue;
  return priceFormat.format(price) + (weight == null ? "" : "/kg");
}

function showReviewReasons(row, item) {
  const review = row.querySelector('[data-field="review_reasons"]');
  const reasons = item.review_reasons?.map((reason) => reviewMessages[reason]).filter(Boolean);
  review.textContent = reasons?.join(" ") ?? (item.needs_review ? "Pendiente de revisión." : "");
  review.hidden = !review.textContent;
}

/** Display the receipt and resolve category labels from the local catalog. */
async function showExtraction(ticket) {
  if (!subcategoryLabels) {
    try {
      const response = await fetch("/api/categories");
      if (response.ok) {
        const categories = await response.json();
        subcategoryLabels = new Map(categories.flatMap(({ name, subcategories }) =>
          subcategories.map((subcategory) => [subcategory.id, `${name} → ${subcategory.name}`]),
        ));
      }
    } catch {
      // The ticket remains readable if the catalog request fails.
    }
  }
  receiptDetails.textContent =
    `Fecha de compra: ${ticket.purchase_date ?? missingValue} · Tienda: ${ticket.purchase_location ?? missingValue}`;
  const rows = document.createDocumentFragment();
  for (const item of ticket.items) {
    const row = itemTemplate.content.cloneNode(true);
    row.querySelector('[data-field="name"]').textContent =
      item.normalized_name ?? item.name ?? "Artículo sin identificar";
    row.querySelector('[data-field="raw_name"]').textContent = item.name ?? missingValue;
    row.querySelector('[data-field="subcategory"]').textContent = item.subcategory_id === null
      ? "Sin clasificar"
      : subcategoryLabels?.get(item.subcategory_id) ?? `Subcategoría ${item.subcategory_id}`;
    row.querySelector('[data-field="unit_price"]').textContent = formatUnitPrice(item);
    row.querySelector('[data-field="line_total"]').textContent =
      item.line_total === null ? missingValue : priceFormat.format(item.line_total);
    row.querySelector('[data-field="quantity"]').textContent = formatPurchasedQuantity(item);
    showReviewReasons(row, item);
    rows.append(row);
  }
  extractedItems.replaceChildren(rows);
  extractionResult.hidden = false;
}

function renderSavedProducts(products) {
  const groups = new Map();
  products.sort((first, second) =>
    Number(first.category === null) - Number(second.category === null)
    || catalogOrder.compare(first.category ?? "", second.category ?? "")
    || catalogOrder.compare(first.subcategory ?? "", second.subcategory ?? "")
    || catalogOrder.compare(first.name ?? "", second.name ?? ""),
  );
  const content = document.createDocumentFragment();
  for (const product of products) {
    if (!groups.has(product.category)) {
      const section = document.createElement("section");
      section.className = "saved-category";
      const heading = document.createElement("h3");
      heading.textContent = product.category ?? "Pendientes de clasificación";
      section.append(heading);
      content.append(section);
      groups.set(product.category, { section, subcategories: new Map() });
    }
    const { section, subcategories } = groups.get(product.category);
    if (!subcategories.has(product.subcategory)) {
      if (product.subcategory !== null) {
        const heading = document.createElement("h4");
        heading.textContent = product.subcategory;
        section.append(heading);
      }
      const list = document.createElement("ul");
      section.append(list);
      subcategories.set(product.subcategory, list);
    }
    subcategories.get(product.subcategory).append(renderSavedProduct(product));
  }
  savedProductGroups.replaceChildren(content);
}

function renderSavedProduct(product) {
  const row = savedProductTemplate.content.cloneNode(true);
  row.querySelector('[data-field="name"]').textContent = product.name ?? "Artículo sin identificar";
  const purchaseDate = product.purchase_date
    ? dateFormat.format(new Date(`${product.purchase_date}T00:00:00Z`))
    : null;
  const purchase = row.querySelector('[data-field="purchase"]');
  purchase.textContent = [purchaseDate, product.purchase_location].filter(Boolean).join(" · ");
  purchase.hidden = !purchase.textContent;
  row.querySelector('[data-field="quantity"]').textContent = formatPurchasedQuantity(product);
  row.querySelector('[data-field="unit_price"]').textContent = formatUnitPrice(product);
  row.querySelector('[data-field="line_total"]').textContent =
    product.line_total === null ? missingValue : priceFormat.format(product.line_total);
  showReviewReasons(row, product);
  return row;
}

async function loadSavedProducts() {
  savedProductsRequest?.abort();
  const request = new AbortController();
  savedProductsRequest = request;
  try {
    const response = await fetch("/api/products", { cache: "no-store", signal: request.signal });
    if (!response.ok) throw new Error("Saved products request failed.");
    const products = await response.json();
    renderSavedProducts(products);
    savedProductsStatus.dataset.state = "";
    savedProductsStatus.textContent = products.length ? "" : "Aún no hay productos guardados.";
  } catch {
    if (request.signal.aborted) return;
    savedProductsStatus.dataset.state = "error";
    savedProductsStatus.textContent = "No se pudieron cargar los productos guardados. Recarga la página.";
  }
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
  savedProductsLink.hidden = true;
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
      void loadSavedProducts();
      savedProductsLink.hidden = false;
      const hasUnclassifiedItems = data.extraction.items.some((item) => item.subcategory_id === null);
      let message = "Ticket guardado como borrador.";
      if (data.classification_incomplete) {
        message = "Ticket guardado. La clasificación quedó incompleta. Revisa los artículos sin categoría.";
      } else if (hasUnclassifiedItems) {
        message = "Ticket guardado. Los artículos sin categoría aparecen en Pendientes de clasificación.";
      }
      showStatus(message, "success");
      await showExtraction(data.extraction);
    }
  } catch {
    showStatus("No se pudo conectar con el servidor. Inténtalo de nuevo.", "error");
    submit.disabled = false;
  } finally {
    input.disabled = false;
    submit.textContent = "Subir foto";
  }
});

void loadSavedProducts();
