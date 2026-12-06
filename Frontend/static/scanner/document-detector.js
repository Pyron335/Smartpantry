import { config } from "./config.js";
import { centerOf, distance, isConvexQuad, orderCorners, quadDimensions } from "./geometry.js";

/** Score a paper outline using median inside-to-outside contrast on its sides. */
function paperEdgeScore(points, gray, width, height, still) {
  const center = centerOf(points);
  let score = 0;
  let contrastingEdges = 0;
  for (let index = 0; index < 4; index += 1) {
    const start = points[index];
    const end = points[(index + 1) % 4];
    const length = distance(start, end);
    const nx = (start.y - end.y) / length;
    const ny = (end.x - start.x) / length;
    const offset = Math.max(3, Math.min(12, distance(start, center) * 0.04));
    const contrasts = [0.2, 0.4, 0.6, 0.8].map((fraction) => {
      const x = start.x + (end.x - start.x) * fraction;
      const y = start.y + (end.y - start.y) * fraction;
      const pixel = (px, py) => gray[
        Math.max(0, Math.min(height - 1, Math.round(py))) * width
          + Math.max(0, Math.min(width - 1, Math.round(px)))
      ];
      return pixel(x + nx * offset, y + ny * offset) - pixel(x - nx * offset, y - ny * offset);
    }).sort((a, b) => a - b);
    const contrast = (contrasts[1] + contrasts[2]) / 2;
    if (contrast > (still ? 5 : 9)) contrastingEdges += 1;
    // Print or a shadow can obscure one side of an otherwise well-supported still contour.
    score += Math.min(still ? Math.max(0, contrast) : contrast, 85);
  }
  return contrastingEdges >= 3 && score > (still ? 26 : 55) ? score : 0;
}

/** Collect convex paper candidates from one edge or brightness mask and release contour matrices. */
function candidatesInMask(cv, mask, gray, width, height, still) {
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();
  const approx = new cv.Mat();
  const candidates = [];
  try {
    cv.findContours(mask, contours, hierarchy, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    for (let index = 0; index < contours.size(); index += 1) {
      const contour = contours.get(index);
      try {
        const area = cv.contourArea(contour);
        if (area < width * height * 0.035) continue;
        const length = cv.arcLength(contour, true);
        for (const tolerance of [0.012, 0.022, 0.035]) {
          cv.approxPolyDP(contour, approx, length * tolerance, true);
          if (approx.rows !== 4 || !cv.isContourConvex(approx)) continue;
          if (area / cv.contourArea(approx) < 0.82) continue;
          const coords = approx.data32S;
          const corners = orderCorners(Array.from({ length: 4 }, (_, i) => ({
            x: coords[i * 2], y: coords[i * 2 + 1],
          })));
          if (corners.some(({ x, y }) => x <= 2 || y <= 2 || x >= width - 3 || y >= height - 3)) {
            continue;
          }
          const dimensions = quadDimensions(corners);
          if (Math.min(dimensions.width, dimensions.height) < 18) continue;
          const contrast = paperEdgeScore(corners, gray, width, height, still);
          if (contrast === 0) continue;
          const score = contrast * Math.sqrt(area / (width * height));
          candidates.push({ score, corners, area });
          break;
        }
      } finally {
        contour.delete();
      }
    }
    return candidates;
  } finally {
    approx.delete();
    hierarchy.delete();
    contours.delete();
  }
}

/** Test whether a point is inside or on a clockwise convex outline. */
function containsPoint(corners, point) {
  return corners.every(({ x, y }, index) => {
    const next = corners[(index + 1) % 4];
    return (next.x - x) * (point.y - y) >= (next.y - y) * (point.x - x);
  });
}

/** Look for dark detail spread across the interior bands of a candidate. */
function hasDistributedInk([tl, tr, br, bl], ink, width) {
  // Sample the inside of the quadrilateral on a regular grid, away from its outline.
  const sampleRows = 96;
  const sampleColumns = 40;
  const bands = 8;
  const rows = new Uint16Array(bands);
  const columns = new Uint16Array(bands);
  for (let row = 0; row < sampleRows; row += 1) {
    const v = 0.06 + 0.88 * (row + 0.5) / sampleRows;
    const leftX = tl.x + (bl.x - tl.x) * v;
    const leftY = tl.y + (bl.y - tl.y) * v;
    const rightX = tr.x + (br.x - tr.x) * v;
    const rightY = tr.y + (br.y - tr.y) * v;
    for (let column = 0; column < sampleColumns; column += 1) {
      const u = 0.06 + 0.88 * (column + 0.5) / sampleColumns;
      const x = Math.round(leftX + (rightX - leftX) * u);
      const y = Math.round(leftY + (rightY - leftY) * u);
      if (ink[y * width + x]) {
        rows[Math.floor(row * bands / sampleRows)] += 1;
        columns[Math.floor(column * bands / sampleColumns)] += 1;
      }
    }
  }
  return rows.filter((count) => count >= 3).length >= 4
    && columns.filter((count) => count >= 3).length >= 4;
}

/** Reject large backing sheets using contained printed candidates and reuse the scratch mask. */
function filterBackingSheets(cv, candidates, gray, mask, width, height) {
  const imageArea = width * height;
  const textCandidates = new Map();
  let ink;
  /** Initialize the shared ink mask on demand and memoize each candidate's text evidence. */
  function hasText(candidate) {
    if (!ink) {
      // Local contrast isolates print on light paper, including photos with shadows.
      cv.adaptiveThreshold(gray, mask, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 17, 9);
      ink = mask.data;
    }
    if (!textCandidates.has(candidate)) {
      textCandidates.set(candidate, hasDistributedInk(candidate.corners, ink, width));
    }
    return textCandidates.get(candidate);
  }
  return candidates.filter((outer) =>
    (outer.area < imageArea * 0.82 || hasText(outer))
    && (outer.area < imageArea * 0.45 || !candidates.some((inner) =>
      inner.area < outer.area * 0.76
      && inner.corners.every((point) => containsPoint(outer.corners, point))
      && hasText(inner),
    )),
  );
}

/** Estimate a highlight threshold from the upper tail of the grayscale histogram. */
function brightPaperThreshold(pixels) {
  const histogram = new Uint32Array(256);
  for (let index = 0; index < pixels.length; index += 2) histogram[pixels[index]] += 1;
  const topFivePercent = Math.ceil(Math.ceil(pixels.length / 2) * 0.05);
  let count = 0;
  for (let level = 255; level > 0; level -= 1) {
    count += histogram[level];
    if (count >= topFivePercent) return Math.max(0, level - 5);
  }
  return 0;
}

/** Expand a detected outline in paper coordinates while keeping all corners in the image. */
function addMargin(cv, corners, width, height) {
  const unitSquare = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, 1, 0, 1, 1, 0, 1]);
  const paper = cv.matFromArray(4, 1, cv.CV_32FC2, corners.flatMap(({ x, y }) => [x, y]));
  let transform;
  try {
    transform = cv.getPerspectiveTransform(unitSquare, paper);
    const [a, b, c, d, e, f, g, h, i] = transform.data64F;
    const project = ([x, y]) => {
      const z = g * x + h * y + i;
      return { x: (a * x + b * y + c) / z, y: (d * x + e * y + f) / z };
    };
    // Pad the rectified paper evenly. A margin applied in the photo plane can stretch one end.
    for (const margin of [config.cropMargin, config.cropMargin / 2, config.cropMargin / 4]) {
      const low = -margin;
      const high = 1 + margin;
      const padded = [[low, low], [high, low], [high, high], [low, high]].map(project);
      if (padded.every(({ x, y }) => x >= 0 && x < width && y >= 0 && y < height)
        && isConvexQuad(padded)) return padded;
    }
    return corners;
  } finally {
    transform?.delete();
    paper.delete();
    unitSquare.delete();
  }
}

/**
 * Create a synchronous detector that reuses a downsampled canvas across calls.
 * The returned function takes an OpenCV runtime, a drawable source, its pixel
 * dimensions, and detection options. Set still for the extra paper checks.
 * It returns clockwise normalized corners or null when the outlines are ambiguous or absent.
 */
export function createDocumentDetector() {
  const sample = document.createElement("canvas");
  const context = sample.getContext("2d", { willReadFrequently: true });
  return (cv, source, width, height, { maxSide, still = false }) => {
    const scale = Math.min(1, maxSide / Math.max(width, height));
    const w = Math.max(1, Math.round(width * scale));
    const h = Math.max(1, Math.round(height * scale));
    if (sample.width !== w || sample.height !== h) {
      sample.width = w;
      sample.height = h;
    }
    context.drawImage(source, 0, 0, w, h);
    const image = cv.matFromImageData(context.getImageData(0, 0, w, h));
    const gray = new cv.Mat();
    const blurred = new cv.Mat();
    const mask = new cv.Mat();
    const kernel = cv.Mat.ones(3, 3, cv.CV_8U);
    try {
      cv.cvtColor(image, gray, cv.COLOR_RGBA2GRAY);
      cv.GaussianBlur(gray, blurred, new cv.Size(5, 5), 0);
      cv.Canny(blurred, mask, still ? 10 : 35, still ? 22 : 100);
      cv.morphologyEx(mask, mask, cv.MORPH_CLOSE, kernel);
      const edges = candidatesInMask(cv, mask, blurred.data, w, h, still);
      // A light-paper mask also recovers continuous borders interrupted in the edge map.
      const otsuThreshold = cv.threshold(blurred, mask, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);
      cv.morphologyEx(mask, mask, cv.MORPH_CLOSE, kernel);
      const lightPaper = candidatesInMask(cv, mask, blurred.data, w, h, still);
      let candidates = edges.concat(lightPaper);
      if (still) {
        // On pale backgrounds, Otsu often separates the dark print from both light papers.
        const brightThreshold = brightPaperThreshold(blurred.data);
        if (brightThreshold > otsuThreshold + 4) {
          cv.threshold(blurred, mask, brightThreshold, 255, cv.THRESH_BINARY);
          cv.morphologyEx(mask, mask, cv.MORPH_CLOSE, kernel);
          candidates = candidates.concat(candidatesInMask(cv, mask, blurred.data, w, h, still));
        }
        candidates = filterBackingSheets(cv, candidates, gray, mask, w, h);
      }
      const best = candidates.reduce((top, candidate) =>
        candidate.score > (top?.score ?? 0) ? candidate : top, null);
      if (!best) return null;
      const center = centerOf(best.corners);
      // The masks can both detect the same paper. Leave separate, similarly strong candidates for manual review.
      if (candidates.some(({ score, corners }) => score >= best.score * 0.65
        && !containsPoint(corners, center) && !containsPoint(best.corners, centerOf(corners)))) return null;
      return addMargin(cv, best.corners, w - 1, h - 1).map(({ x, y }) => ({
        x: x / (w - 1),
        y: y / (h - 1),
      }));
    } finally {
      kernel.delete();
      mask.delete();
      blurred.delete();
      gray.delete();
      image.delete();
    }
  };
}
