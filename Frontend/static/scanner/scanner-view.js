import { clamp, isConvexQuad } from "./geometry.js";

/**
 * Bind scanner markup to rendering operations and controller callbacks.
 * @param {HTMLFormElement} form Scanner form containing the camera, editor, and preview sections.
 * @returns {Object} View operations plus the video and source canvas owned by the controller.
 */
export function scannerView(form) {
  const find = (id) => form.querySelector(`#${id}`);
  const sections = Object.fromEntries(["start", "camera", "editor", "preview"].map(
    (name) => [name, find(`scanner-${name}`)],
  ));
  const gallery = find("photo");
  const dropZone = find("drop-zone");
  const cameraStage = find("camera-stage");
  const video = find("camera-video");
  const cropStage = find("crop-stage");
  const canvas = find("original-image");
  const preview = find("preview");
  const submit = find("submit");
  const crop = find("preview-crop");
  const complete = find("preview-original");
  const retake = find("retake-photo");
  const capture = find("capture-photo");
  const edit = find("edit-crop");
  const handles = [...cropStage.querySelectorAll(".crop-handle")];
  const status = find("status");

  /** Display only the section associated with the selected scanner stage. */
  function show(stage) {
    for (const [name, section] of Object.entries(sections)) section.hidden = name !== stage;
  }

  /** Publish feedback through the scanner's live region and status styles. */
  function setStatus(message = "", state = "") {
    status.textContent = message;
    status.dataset.state = state;
  }

  /** Map normalized corners into the overlay's percentage-based SVG view box. */
  function drawOutline(polygon, points) {
    polygon.setAttribute("points", points?.map(({ x, y }) => `${x * 100},${y * 100}`).join(" ") ?? "");
  }

  /** Update the crop outline and align all four keyboard and pointer handles. */
  function setCorners(points) {
    drawOutline(find("crop-outline"), points);
    handles.forEach((handle, index) => {
      handle.style.left = `${100 * points[index].x}%`;
      handle.style.top = `${100 * points[index].y}%`;
    });
  }

  /** Keep the overlay stage in the same aspect ratio as its media. */
  function setStageSize(stage, width, height) {
    stage.style.setProperty("--media-ratio", width / height);
  }

  return {
    video, canvas, show, setStatus, setCorners,
    setLiveOutline: (points) => drawOutline(find("live-outline"), points),
    /** Show the live stage and enable capture only when a frame is available. */
    setCameraReady(ready) {
      cameraStage.hidden = !ready;
      capture.disabled = !ready;
      if (ready) setStageSize(cameraStage, video.videoWidth, video.videoHeight);
    },
    /** Size the editor from the canvas and choose the matching retake action label. */
    showEditor(fromCamera) {
      setStageSize(cropStage, canvas.width, canvas.height);
      retake.textContent = fromCamera ? "Repetir captura" : "Elegir otra imagen";
      show("editor");
    },
    /** Keep handles and preview actions consistent while preparing an image. */
    setEditorBusy(busy, cropReady) {
      crop.disabled = busy || !cropReady;
      complete.disabled = busy;
      for (const handle of handles) handle.disabled = busy;
    },
    /** Show or clear the controller-owned preview URL. */
    setPreview(url) {
      if (url) preview.src = url;
      else preview.removeAttribute("src");
    },
    /** Prevent duplicate submissions and edits while the upload is pending. */
    setSending(sending) {
      edit.disabled = sending;
      submit.disabled = sending;
      submit.textContent = sending ? "Procesando…" : "Confirmar y procesar ticket";
    },
    focus(id) {
      find(id).focus();
    },
    /** Register callbacks once for form submission, selection, and crop editing. */
    bind(actions) {
      for (const [id, handler] of Object.entries({
        "open-camera": actions.openCamera,
        "capture-photo": actions.capture,
        "close-camera": actions.closeCamera,
        "retake-photo": actions.retake,
        "preview-crop": () => actions.preview(true),
        "preview-original": () => actions.preview(false),
        "edit-crop": actions.edit,
      })) {
        find(id).addEventListener("click", handler);
      }
      form.addEventListener("submit", (event) => {
        event.preventDefault();
        actions.send();
      });
      gallery.addEventListener("change", () => {
        const [file] = gallery.files;
        gallery.value = "";
        if (file) actions.choose(file);
      });
      dropZone.addEventListener("dragover", (event) => {
        event.preventDefault();
        dropZone.classList.add("dragging");
      });
      dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
      dropZone.addEventListener("drop", (event) => {
        event.preventDefault();
        dropZone.classList.remove("dragging");
        const [file] = event.dataTransfer.files;
        if (file) actions.choose(file);
      });

      /** Forward an edit only when it preserves a convex crop and changes a coordinate. */
      function moveCorner(index, point) {
        const corners = actions.corners();
        if (corners[index].x === point.x && corners[index].y === point.y) return;
        const next = corners.map((current, position) => position === index ? point : current);
        if (isConvexQuad(next)) actions.changeCorners(next);
      }

      handles.forEach((handle, index) => {
        handle.addEventListener("pointerdown", (event) => {
          if (event.button !== 0) return;
          handle.setPointerCapture(event.pointerId);
        });
        handle.addEventListener("pointermove", (event) => {
          if (!handle.hasPointerCapture(event.pointerId)) return;
          const bounds = canvas.getBoundingClientRect();
          moveCorner(index, {
            x: clamp((event.clientX - bounds.left) / bounds.width),
            y: clamp((event.clientY - bounds.top) / bounds.height),
          });
        });
        handle.addEventListener("keydown", (event) => {
          const direction = {
            ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
          }[event.key];
          if (!direction) return;
          event.preventDefault();
          const { x, y } = actions.corners()[index];
          const step = event.shiftKey ? 0.05 : 0.01;
          moveCorner(index, { x: clamp(x + direction[0] * step), y: clamp(y + direction[1] * step) });
        });
      });
    },
  };
}
