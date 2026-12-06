import { mountScanner } from "./scanner/scanner.js";
const form = document.querySelector("#upload-form");
const statusMessage = document.querySelector("#status");
const extractionMode = document.querySelector("#extraction-mode");
const extractionResult = document.querySelector("#extraction-result");
const receiptDetails = document.querySelector("#receipt-details");
const extractedItems = document.querySelector("#extracted-items");
const itemTemplate = document.querySelector("#extraction-item-template");
const savedProductsStatus = document.querySelector("#saved-products-status");
const savedProductGroups = document.querySelector("#saved-product-groups");
const savedProductTemplate = document.querySelector("#saved-product-template");
const savedProductsLink = document.querySelector("#saved-products-link");
const deleteHistory = document.querySelector("#delete-history");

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
let subcategoryLabels;
let savedProductsRequest;
let scanResults;
let savedProducts = [];
let deletionPending = false;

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

/** Format purchased kilograms or whole pieces for display. */
function formatPurchasedQuantity({ quantity, weight_kg: weight }) {
  if (weight != null) return `${quantityFormat.format(weight)} kg`;
  return quantity == null ? missingValue : `${quantity} ud.`;
}

/** Format the API's derived price using the quantity or weight basis of the line. */
function formatUnitPrice({ unit_price: price, quantity, weight_kg: weight }) {
  if (price == null || (weight == null && quantity == null)) return missingValue;
  return priceFormat.format(price) + (weight == null ? "" : "/kg");
}

/** Display known review codes as localized messages in the supplied item row. */
function showReviewReasons(row, item) {
  const review = row.querySelector('[data-field="review_reasons"]');
  const reasons = item.review_reasons?.map((reason) => reviewMessages[reason]).filter(Boolean);
  review.textContent = reasons?.join(" ") ?? (item.needs_review ? "Pendiente de revisión." : "");
  review.hidden = !review.textContent;
}

/** Resolve category labels and render the extracted lines if the scan is still current. */
async function showExtraction(ticket, signal) {
  if (!subcategoryLabels) {
    try {
      const response = await fetch("/api/categories", { signal });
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
  if (signal.aborted) return;
  receiptDetails.textContent =
    `Fecha de compra: ${ticket.purchase_date ?? missingValue} · Tienda: ${ticket.purchase_location ?? missingValue}`;
  const rows = document.createDocumentFragment();
  for (const item of ticket.items) {
    const row = itemTemplate.content.cloneNode(true);
    row.querySelector('[data-field="name"]').textContent =
      item.normalized_name ?? "Artículo sin identificar";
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

/** Sort and group the current purchase history, then replace the complete list. */
function renderSavedProducts(products) {
  savedProducts = products;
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
  updateDeletionControls();
}

/** Populate one saved-product row, including its stable deletion ID. */
function renderSavedProduct(product) {
  const row = savedProductTemplate.content.cloneNode(true);
  const name = product.name ?? "Artículo sin identificar";
  row.querySelector('[data-field="name"]').textContent = name;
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
  const deleteProduct = row.querySelector("[data-delete-product]");
  deleteProduct.dataset.deleteProduct = product.id ?? "";
  deleteProduct.setAttribute("aria-label", `Borrar ${name}`);
  showReviewReasons(row, product);
  return row;
}

/** Reload the unpaginated history and discard any superseded response. */
async function loadSavedProducts() {
  savedProductsRequest?.abort();
  const request = new AbortController();
  savedProductsRequest = request;
  try {
    const response = await fetch("/api/products", { cache: "no-store", signal: request.signal });
    if (!response.ok) throw new Error("Saved products request failed.");
    const products = await response.json();
    if (request.signal.aborted) return;
    renderSavedProducts(products);
    savedProductsStatus.dataset.state = "";
    savedProductsStatus.textContent = products.length ? "" : "Aún no hay productos guardados.";
  } catch {
    if (request.signal.aborted) return;
    savedProductsStatus.dataset.state = "error";
    savedProductsStatus.textContent = "No se pudieron cargar los productos guardados. Recarga la página.";
  }
}

/** Synchronize deletion buttons with the rendered rows and any pending deletion. */
function updateDeletionControls() {
  deleteHistory.hidden = savedProducts.length === 0;
  deleteHistory.disabled = deletionPending;
  for (const button of savedProductGroups.querySelectorAll("[data-delete-product]")) {
    button.hidden = !button.dataset.deleteProduct;
    button.disabled = deletionPending;
  }
}

/** Delete one saved line by ID, or clear all history when the ID is omitted. */
async function deletePurchases(productId) {
  if (deletionPending) return;
  deletionPending = true;
  updateDeletionControls();
  savedProductsStatus.dataset.state = "";
  savedProductsStatus.textContent = productId ? "Borrando producto…" : "Borrando historial…";

  try {
    const url = productId ? `/api/products/${encodeURIComponent(productId)}` : "/api/receipts";
    const response = await fetch(url, { method: "DELETE" });
    if (response.status !== 204) {
      const body = await response.json().catch(() => null);
      throw new Error(body?.detail || "No se pudo completar el borrado.");
    }

    savedProductsRequest?.abort();
    renderSavedProducts(productId ? savedProducts.filter(({ id }) => id !== productId) : []);
    scanResults?.abort();
    extractionResult.hidden = true;
    savedProductsLink.hidden = true;
    showStatus("");
    savedProductsStatus.dataset.state = "success";
    savedProductsStatus.textContent = productId ? "Producto borrado." : "Historial borrado.";
    document.querySelector("#saved-products-title").focus();
  } catch (error) {
    savedProductsStatus.dataset.state = "error";
    savedProductsStatus.textContent = error instanceof TypeError ? "No se pudo contactar con el servidor." : error.message;
  } finally {
    deletionPending = false;
    updateDeletionControls();
  }
}

deleteHistory.addEventListener("click", () => void deletePurchases());
savedProductGroups.addEventListener("click", (event) => {
  const button = event.target.closest("[data-delete-product]");
  if (button?.dataset.deleteProduct) void deletePurchases(button.dataset.deleteProduct);
});

/** Show the validation-only notice using the backend's current extraction mode. */
async function showExtractionMode() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) return;
    const { extraction_enabled: enabled } = await response.json();
    extractionMode.hidden = enabled !== false;
  } catch {
    // The upload response always reports whether the ticket was processed.
  }
}

mountScanner(form, {
  onScanStarted() {
    scanResults?.abort();
    scanResults = new AbortController();
    extractionResult.hidden = true;
    savedProductsLink.hidden = true;
  },
  async onResult(data) {
    if (!data.extraction) {
      extractionMode.hidden = false;
      showStatus("Ticket recibido y validado. Gemini está desactivado en este servidor.", "success");
      return;
    }
    if (data.extraction.items.length === 0) {
      showStatus("Gemini no encontró artículos legibles en el ticket.");
      return;
    }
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
    await showExtraction(data.extraction, scanResults.signal);
  },
});

void loadSavedProducts();
void showExtractionMode();
