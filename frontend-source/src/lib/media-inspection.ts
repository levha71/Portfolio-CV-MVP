import {
  detectMediaType,
  validateMediaMetadata,
  type MediaKind,
  type MediaMetadata,
  type ValidationIssue,
} from "./readiness";

export type LocalMediaInspection = {
  detectedMimeType: string | null;
  metadata: MediaMetadata;
  issues: ValidationIssue[];
};

export async function inspectLocalMedia(
  file: File,
  kind: MediaKind,
): Promise<LocalMediaInspection> {
  const header = new Uint8Array(await file.slice(0, 16).arrayBuffer());
  const detectedMimeType = detectMediaType(header);

  let metadata: MediaMetadata = {
    mimeType: detectedMimeType,
    sizeBytes: file.size,
  };

  const resourceIssues = validateMediaMetadata(kind, metadata).filter(
    (issue) =>
      issue.code === "EMPTY_FILE" ||
      issue.code === "FILE_TOO_LARGE" ||
      issue.code === "UNSUPPORTED_MEDIA",
  );
  if (resourceIssues.length > 0) {
    return { detectedMimeType, metadata, issues: resourceIssues };
  }

  if (detectedMimeType && file.type && file.type !== detectedMimeType) {
    return {
      detectedMimeType,
      metadata,
      issues: [{ code: "UNSUPPORTED_MEDIA" }],
    };
  }

  if (detectedMimeType && kind === "portrait" && detectedMimeType.startsWith("image/")) {
    try {
      const bitmap = await createImageBitmap(file);
      metadata = {
        ...metadata,
        width: bitmap.width,
        height: bitmap.height,
      };
      bitmap.close();
    } catch {
      return {
        detectedMimeType,
        metadata,
        issues: [{ code: "INVALID_DIMENSIONS" }],
      };
    }
  } else if (
    detectedMimeType &&
    kind === "video" &&
    detectedMimeType.startsWith("video/")
  ) {
    const videoMetadata = await readVideoMetadata(file);
    if (!videoMetadata) {
      return {
        detectedMimeType,
        metadata,
        issues: [
          { code: "INVALID_DIMENSIONS" },
          { code: "INVALID_DURATION" },
        ],
      };
    }
    metadata = { ...metadata, ...videoMetadata };
  }

  return {
    detectedMimeType,
    metadata,
    issues: validateMediaMetadata(kind, metadata),
  };
}

function readVideoMetadata(
  file: File,
): Promise<Pick<MediaMetadata, "width" | "height" | "durationSeconds"> | null> {
  return new Promise((resolve) => {
    const objectUrl = URL.createObjectURL(file);
    const video = document.createElement("video");
    let settled = false;

    const finish = (
      result: Pick<MediaMetadata, "width" | "height" | "durationSeconds"> | null,
    ) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timeout);
      video.pause();
      video.removeAttribute("src");
      video.load();
      URL.revokeObjectURL(objectUrl);
      resolve(result);
    };

    const timeout = window.setTimeout(() => finish(null), 10_000);
    video.preload = "metadata";
    video.muted = true;
    video.onloadedmetadata = () => {
      finish({
        width: video.videoWidth,
        height: video.videoHeight,
        durationSeconds: video.duration,
      });
    };
    video.onerror = () => finish(null);
    video.src = objectUrl;
  });
}