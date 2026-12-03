import assert from "node:assert/strict";
import { test } from "node:test";

import {
  detectMediaType,
  evaluatePrototypeOutcome,
  FILE_LIMITS,
  validateMediaMetadata,
} from "./readiness.ts";

test("recognizes supported media from file signatures, not filenames", () => {
  assert.equal(
    detectMediaType(Uint8Array.from([0xff, 0xd8, 0xff, 0x00])),
    "image/jpeg",
  );
  assert.equal(
    detectMediaType(
      Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    ),
    "image/png",
  );
  assert.equal(
    detectMediaType(
      Uint8Array.from([
        0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x6d,
      ]),
    ),
    "video/mp4",
  );
  assert.equal(detectMediaType(Uint8Array.from([0x00, 0x01, 0x02])), null);
});

test("rejects unsupported media and images above the decode pixel limit", () => {
  const issues = validateMediaMetadata("portrait", {
    mimeType: "application/pdf",
    sizeBytes: 1_024,
    width: 8_000,
    height: 6_000,
  });

  assert.deepEqual(
    issues.map((issue) => issue.code),
    ["UNSUPPORTED_MEDIA", "IMAGE_TOO_LARGE_TO_DECODE"],
  );
});

test("rejects oversized or overlong videos before any recognition step", () => {
  const issues = validateMediaMetadata("video", {
    mimeType: "video/mp4",
    sizeBytes: FILE_LIMITS.videoBytes + 1,
    width: 1_920,
    height: 1_080,
    durationSeconds: FILE_LIMITS.videoDurationSeconds + 1,
  });

  assert.deepEqual(
    issues.map((issue) => issue.code),
    ["FILE_TOO_LARGE", "VIDEO_TOO_LONG"],
  );
});

test("reports no suitable frames separately from a negative identity finding", () => {
  assert.deepEqual(
    evaluatePrototypeOutcome({
      inputIssues: [],
      qualityAssessment: "no_suitable_frames",
      matcherEnabled: false,
    }),
    { status: "NO_SUITABLE_FRAMES", reason: "NO_USABLE_SAMPLES" },
  );
});

test("returns inconclusive when image quality has not been assessed", () => {
  assert.deepEqual(
    evaluatePrototypeOutcome({
      inputIssues: [],
      qualityAssessment: "not_assessed",
      matcherEnabled: false,
    }),
    { status: "INCONCLUSIVE", reason: "QUALITY_NOT_ASSESSED" },
  );
});

test("returns inconclusive for insufficient evidence", () => {
  assert.deepEqual(
    evaluatePrototypeOutcome({
      inputIssues: [],
      qualityAssessment: "insufficient_evidence",
      matcherEnabled: true,
    }),
    { status: "INCONCLUSIVE", reason: "INSUFFICIENT_QUALITY_EVIDENCE" },
  );
});

test("never manufactures a match when the matcher is disabled", () => {
  assert.deepEqual(
    evaluatePrototypeOutcome({
      inputIssues: [],
      qualityAssessment: "sufficient_evidence",
      matcherEnabled: false,
    }),
    { status: "INCONCLUSIVE", reason: "MATCHER_DISABLED" },
  );
});

test("rejects invalid input as a processing error", () => {
  assert.deepEqual(
    evaluatePrototypeOutcome({
      inputIssues: [{ code: "UNSUPPORTED_MEDIA" }],
      qualityAssessment: "not_assessed",
      matcherEnabled: false,
    }),
    { status: "PROCESSING_ERROR", reason: "INVALID_INPUT" },
  );
});