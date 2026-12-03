export type MediaKind = "portrait" | "video";

export type MediaMetadata = {
  mimeType: string | null;
  sizeBytes: number;
  width?: number;
  height?: number;
  durationSeconds?: number;
};

export type ValidationIssueCode =
  | "EMPTY_FILE"
  | "FILE_TOO_LARGE"
  | "UNSUPPORTED_MEDIA"
  | "INVALID_DIMENSIONS"
  | "IMAGE_TOO_LARGE_TO_DECODE"
  | "INVALID_DURATION"
  | "VIDEO_TOO_LONG";

export type ValidationIssue = {
  code: ValidationIssueCode;
};

export type PrototypeStatus =
  | "PROCESSING_ERROR"
  | "NO_SUITABLE_FRAMES"
  | "INCONCLUSIVE";

export type PrototypeOutcome = {
  status: PrototypeStatus;
  reason:
    | "INVALID_INPUT"
    | "NO_USABLE_SAMPLES"
    | "QUALITY_NOT_ASSESSED"
    | "INSUFFICIENT_QUALITY_EVIDENCE"
    | "MATCHER_DISABLED"
    | "MATCHER_RESULT_UNAVAILABLE";
};

export const FILE_LIMITS = {
  portraitBytes: 10_000_000,
  videoBytes: 100_000_000,
  videoDurationSeconds: 240,
  portraitPixels: 2_073_600,
  videoDimension: 4_096,
  videoPixels: 2_073_600,
} as const;

const portraitTypes = new Set(["image/jpeg", "image/png"]);
const videoTypes = new Set(["video/mp4"]);

export function detectMediaType(header: Uint8Array): string | null {
  if (header.length >= 3 && header[0] === 0xff && header[1] === 0xd8 && header[2] === 0xff) {
    return "image/jpeg";
  }

  if (
    header.length >= 8 &&
    header[0] === 0x89 &&
    header[1] === 0x50 &&
    header[2] === 0x4e &&
    header[3] === 0x47 &&
    header[4] === 0x0d &&
    header[5] === 0x0a &&
    header[6] === 0x1a &&
    header[7] === 0x0a
  ) {
    return "image/png";
  }

  if (
    header.length >= 12 &&
    ascii(header, 0, 4) === "RIFF" &&
    ascii(header, 8, 12) === "WEBP"
  ) {
    return "image/webp";
  }

  if (header.length >= 8 && ascii(header, 4, 8) === "ftyp") {
    return "video/mp4";
  }

  if (
    header.length >= 4 &&
    header[0] === 0x1a &&
    header[1] === 0x45 &&
    header[2] === 0xdf &&
    header[3] === 0xa3
  ) {
    return "video/webm";
  }

  return null;
}

function ascii(bytes: Uint8Array, start: number, end: number): string {
  return String.fromCharCode(...bytes.slice(start, end));
}

export function validateMediaMetadata(
  kind: MediaKind,
  metadata: MediaMetadata,
): ValidationIssue[] {
  const issues: ValidationIssue[] = [];

  if (!Number.isFinite(metadata.sizeBytes) || metadata.sizeBytes <= 0) {
    issues.push({ code: "EMPTY_FILE" });
  }

  const maxBytes = kind === "portrait" ? FILE_LIMITS.portraitBytes : FILE_LIMITS.videoBytes;
  if (metadata.sizeBytes > maxBytes) {
    issues.push({ code: "FILE_TOO_LARGE" });
  }

  const allowedTypes = kind === "portrait" ? portraitTypes : videoTypes;
  if (!metadata.mimeType || !allowedTypes.has(metadata.mimeType)) {
    issues.push({ code: "UNSUPPORTED_MEDIA" });
  }

  if (kind === "portrait") {
    const { width, height } = metadata;
    if (
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      width! <= 0 ||
      height! <= 0
    ) {
      issues.push({ code: "INVALID_DIMENSIONS" });
    } else if (width! * height! > FILE_LIMITS.portraitPixels) {
      issues.push({ code: "IMAGE_TOO_LARGE_TO_DECODE" });
    }
  } else {
    const { width, height, durationSeconds } = metadata;
    if (
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      width! <= 0 ||
      height! <= 0 ||
      width! > FILE_LIMITS.videoDimension ||
      height! > FILE_LIMITS.videoDimension ||
      width! * height! > FILE_LIMITS.videoPixels
    ) {
      issues.push({ code: "INVALID_DIMENSIONS" });
    }
    if (!Number.isFinite(durationSeconds) || durationSeconds! <= 0) {
      issues.push({ code: "INVALID_DURATION" });
    } else if (durationSeconds! > FILE_LIMITS.videoDurationSeconds) {
      issues.push({ code: "VIDEO_TOO_LONG" });
    }
  }

  return issues;
}

export type QualityAssessment =
  | "not_assessed"
  | "no_suitable_frames"
  | "insufficient_evidence"
  | "sufficient_evidence";

export function evaluatePrototypeOutcome(input: {
  inputIssues: readonly ValidationIssue[];
  qualityAssessment: QualityAssessment;
  matcherEnabled: boolean;
}): PrototypeOutcome {
  if (input.inputIssues.length > 0) {
    return { status: "PROCESSING_ERROR", reason: "INVALID_INPUT" };
  }

  if (input.qualityAssessment === "no_suitable_frames") {
    return { status: "NO_SUITABLE_FRAMES", reason: "NO_USABLE_SAMPLES" };
  }

  if (input.qualityAssessment === "not_assessed") {
    return { status: "INCONCLUSIVE", reason: "QUALITY_NOT_ASSESSED" };
  }

  if (input.qualityAssessment === "insufficient_evidence") {
    return { status: "INCONCLUSIVE", reason: "INSUFFICIENT_QUALITY_EVIDENCE" };
  }

  if (!input.matcherEnabled) {
    return { status: "INCONCLUSIVE", reason: "MATCHER_DISABLED" };
  }

  // This prototype intentionally has no matching implementation or success path.
  return { status: "INCONCLUSIVE", reason: "MATCHER_RESULT_UNAVAILABLE" };
}
