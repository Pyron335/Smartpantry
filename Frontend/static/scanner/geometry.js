import { config } from "./config.js";

/** @typedef {{x: number, y: number}} Point */

/** @returns {Point[]} A fresh clockwise outline of the full image in normalized coordinates. */
export function fullFrame() {
  return [{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }];
}

/** Constrain a normalized coordinate to the visible image interval [0, 1]. */
export function clamp(value) {
  return Math.max(0, Math.min(1, value));
}

/** Return the Euclidean distance between two points in the units of their coordinates. */
export function distance(first, second) {
  return Math.hypot(first.x - second.x, first.y - second.y);
}

/** Return the arithmetic mean of the positions in a nonempty point list. */
export function centerOf(points) {
  return {
    x: points.reduce((sum, point) => sum + point.x, 0) / points.length,
    y: points.reduce((sum, point) => sum + point.y, 0) / points.length,
  };
}

/** Return a clockwise copy of the corners with the upper-left diagonal point first. */
export function orderCorners(points) {
  const center = centerOf(points);
  const clockwise = [...points].sort((a, b) =>
    Math.atan2(a.y - center.y, a.x - center.x) - Math.atan2(b.y - center.y, b.x - center.x),
  );
  // Start at the upper-left diagonal. Cyclic ordering still works for rotated documents.
  const first = clockwise.reduce((best, point, index) =>
    point.x + point.y < clockwise[best].x + clockwise[best].y ? index : best, 0);
  return clockwise.slice(first).concat(clockwise.slice(0, first));
}

/** Check that four clockwise canvas points enclose a convex, nondegenerate area. */
export function isConvexQuad(points) {
  return points.length === 4 && points.every((a, index) => {
    const b = points[(index + 1) % 4];
    const c = points[(index + 2) % 4];
    return (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x) > 0;
  });
}

/** Estimate width and height from the mean lengths of opposing edges. */
export function quadDimensions([tl, tr, br, bl]) {
  return {
    width: (distance(tl, tr) + distance(bl, br)) / 2,
    height: (distance(tl, bl) + distance(tr, br)) / 2,
  };
}

/** Fit source dimensions within scanner limits and keep extra length for narrow receipts. */
export function normalizedSize(width, height) {
  const short = Math.min(width, height);
  const long = Math.max(width, height);
  const longLimit = Math.min(config.maxLongSide, Math.max(
    config.referenceLongSide, config.referenceShortSide * long / short,
  ));
  const scale = Math.min(1, config.referenceShortSide / short, longLimit / long);
  return { width: Math.round(width * scale), height: Math.round(height * scale) };
}
